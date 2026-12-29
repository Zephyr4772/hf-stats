"""The only module that makes network requests."""

import hashlib
import json
import os
import re
import ssl
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import truststore

from . import __version__
from .cache import Cache
from .errors import Gated, HFStatsError, NotFound, RateLimited, Unavailable

HUB = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co"
HISTORY_REPO = "modelpulse/model-pulse-data"
_TOKEN_HOSTS = {"huggingface.co", "datasets-server.huggingface.co"}
_HISTORY_FILES = f"/datasets/{HISTORY_REPO}/resolve/"
# The Hub counts config.json as the download of a `transformers` model, not its weights, so the
# short description at the start of these files can be read without adding to the count.
_FREE_HEADER = re.compile(r"^model(\.safetensors)?(-\d+-of-\d+)?\.safetensors$")
_MAX_HEADER = 20 * 2**20
_FIRST_READ = 128 * 1024  # enough for most files, so they take one request
_HEADER_TTL = 30 * 86400
_MAX_WAIT = 10  # longest we'll sleep on a rate limit before giving up


@dataclass
class Page:
    data: Any
    next_url: str | None = None
    total: int | None = None
    fetched_at: float = 0  # when it left the server, not when it left the cache


def find_token() -> str | None:
    """The user's own token, from the places the official `hf` CLI uses."""
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() in {"1", "TRUE", "YES", "ON"}:
        return None
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    path = Path(os.environ.get("HF_TOKEN_PATH") or home / "token")
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except (OSError, ValueError):
        return None


class HubClient:
    def __init__(self, token: str | None = None, cache: Cache | None = None,
                 transport: httpx.BaseTransport | None = None, timeout: float = 25):
        self.token = token
        self.cache = cache or Cache()
        # Scope cached answers to the token: private data must never answer an anonymous request.
        self._scope = hashlib.sha256(token.encode()).hexdigest()[:16] if token else "anon"
        self._options = {"transport": transport, "timeout": timeout, "follow_redirects": True,
                         "headers": {"User-Agent": f"hf-stats/{__version__}"},
                         "limits": httpx.Limits(max_connections=8)}
        self._http = httpx.Client(**self._options)
        self._system: httpx.Client | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        self._http.close()
        if self._system:
            self._system.close()

    def _use_system_certificates(self) -> httpx.Client:
        """Office and college networks often add their own certificate to the computer.

        Our bundled list can't know it, but the operating system does. Checks stay on either way.
        """
        with self._lock:
            if self._system is None:
                self._system = httpx.Client(
                    verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), **self._options)
            return self._system

    def __enter__(self) -> "HubClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def request(self, url: str, params: Any = None, headers: dict | None = None,
                retries: int = 2, _free: bool = False) -> httpx.Response:
        parsed = urlparse(url)
        # Requests to /resolve/ count as downloads. Never inflate the repos we measure.
        if ("/resolve/" in parsed.path and not _free
                and not parsed.path.startswith(_HISTORY_FILES)):
            raise HFStatsError("Refusing to fetch a repo file: it would count as a download.")
        headers = dict(headers or {})
        if self.token and parsed.scheme == "https" and parsed.hostname in _TOKEN_HOSTS:
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(retries + 1):
            last = attempt == retries
            http = self._system or self._http
            try:
                try:
                    res = _get(http, url, params, headers)
                except httpx.ConnectError as e:
                    if http is self._system or not _distrusted(e):
                        raise
                    res = _get(self._use_system_certificates(), url, params, headers)
            except httpx.HTTPError as e:
                if _distrusted(e):
                    raise Unavailable(
                        f"The secure connection to {parsed.hostname} isn't trusted. Something on "
                        "this network or computer, such as a proxy or antivirus, may be "
                        "intercepting it. Try another network, and check this computer's date."
                    ) from e
                if last:
                    raise Unavailable(
                        f"Could not reach {parsed.hostname} ({type(e).__name__}).") from e
                time.sleep(0.5 * 2**attempt)
                continue
            if res.status_code == 429:
                wait = _reset_seconds(res)
                if last or wait is None or wait > _MAX_WAIT:
                    hint = "" if self.token else " Setting HF_TOKEN raises the limit."
                    when = f" Try again in {wait}s." if wait is not None else ""
                    raise RateLimited(f"{parsed.hostname} rate limit reached.{when}{hint}", wait)
                time.sleep(wait + 0.5)
                continue
            if res.status_code >= 500:
                if last:
                    raise Unavailable(f"{parsed.hostname} answered {res.status_code}.")
                time.sleep(0.5 * 2**attempt)
                continue
            break
        if res.status_code in (401, 403):
            if parsed.hostname not in _TOKEN_HOSTS:  # only the Hub hides repos this way
                raise Unavailable(f"{parsed.hostname} refused the request ({res.status_code}).")
            if res.headers.get("x-error-code") == "GatedRepo":
                raise Gated("This repo is gated. Accept its terms on the Hub and set HF_TOKEN.")
            raise NotFound("Not found, or private.")
        if res.status_code == 404:
            raise NotFound("Not found.")
        if res.status_code >= 400:
            raise HFStatsError(f"{parsed.hostname} answered {res.status_code}: {res.text[:200]}")
        return res

    @staticmethod
    def has_free_header(raw: dict, path: str) -> bool:
        """Whether reading the start of this file leaves the repo's download count alone."""
        return raw.get("library_name") == "transformers" and bool(_FREE_HEADER.match(path))

    def header(self, raw: dict, path: str) -> dict[str, list[int]]:
        """The name and shape of everything in a weights file, without downloading the weights."""
        if not self.has_free_header(raw, path):
            raise HFStatsError("Refusing to fetch a repo file: it would count as a download.")
        url = f"{HUB}/{raw['id']}/resolve/main/{path}"
        key = f"{self._scope} header {url}"
        hit = self.cache.get(key, _HEADER_TTL)
        if hit is not None:
            return hit
        start = self.request(url, headers={"Range": f"bytes=0-{_FIRST_READ - 1}"},
                             _free=True).content
        length = int.from_bytes(start[:8], "little")
        if len(start) < 8 or length > _MAX_HEADER:
            raise HFStatsError(f"{path} isn't a valid safetensors file.")
        body = start[8:8 + length]
        if len(body) < length:
            rest = f"bytes={len(start)}-{7 + length}"
            body += self.request(url, headers={"Range": rest}, _free=True).content
        try:
            shapes = {name: part["shape"] for name, part in json.loads(body).items()
                      if name != "__metadata__"}
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HFStatsError(f"{path} isn't a valid safetensors file.") from e
        self.cache.set(key, shapes)
        return shapes

    def page(self, url: str, params: Any = None, ttl: float = 600, retries: int = 2) -> Page:
        if not url.startswith("http"):
            url = HUB + url
        key = f"{self._scope} {httpx.URL(url, params=params) if params else url}"
        hit = self.cache.get(key, ttl)
        if hit is not None:
            return Page(**hit)
        res = self.request(url, params, retries=retries)
        try:
            data = res.json()
        except ValueError as e:
            what = "something that isn't JSON" if res.content.strip() else "an empty answer"
            raise Unavailable(f"{urlparse(url).hostname} sent {what}.") from e
        following = re.search(r'<([^>]+)>;\s*rel="next"', res.headers.get("link", ""))
        total = res.headers.get("x-total-count", "")
        page = Page(data, following.group(1) if following else None,
                    int(total) if total.isdigit() else None, time.time())
        self.cache.set(key, page.__dict__)
        return page

    def json(self, url: str, params: Any = None, ttl: float = 600, retries: int = 2) -> Any:
        return self.page(url, params, ttl, retries).data

    def pages(self, url: str, params: Any = None, max_pages: int = 10,
              ttl: float = 600) -> tuple[list, bool]:
        """Every item up to `max_pages`, and whether that was all of them."""
        page = self.page(url, params, ttl)
        items = list(page.data)
        for _ in range(max_pages - 1):
            if not page.next_url:
                break
            page = self.page(page.next_url, ttl=ttl)
            items += page.data
        return items, page.next_url is None


def _get(http: httpx.Client, url: str, params: Any, headers: dict) -> httpx.Response:
    """A server that ignores Range would send whole files, so stop before reading one."""
    if "Range" not in headers:
        return http.get(url, params=params, headers=headers)
    with http.stream("GET", url, params=params, headers=headers) as res:
        if res.status_code == 200:
            raise HFStatsError(f"{urlparse(url).hostname} sent a whole file instead of a part.")
        res.read()
        return res


def _distrusted(e: Exception) -> bool:
    """Whether a certificate check failed. httpx hides that a few causes deep."""
    cause: BaseException | None = e
    while cause is not None:
        if isinstance(cause, ssl.SSLCertVerificationError):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _reset_seconds(res: httpx.Response) -> int | None:
    match = re.search(r"\bt=(\d+)", res.headers.get("ratelimit", ""))
    value = match.group(1) if match else res.headers.get("retry-after", "")
    return int(value) if value.isdigit() else None
