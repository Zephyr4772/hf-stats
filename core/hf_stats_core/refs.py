"""Turn what people paste (ids, prefixed ids, links) into a repo reference."""

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlparse

from .errors import InvalidRef

REPO_TYPES = ("model", "dataset", "space")
_PREFIX = {"models": "model", "datasets": "dataset", "spaces": "space"}
_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
_NAME = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,95})$")
# First path segments on huggingface.co that are site pages, not owners.
_RESERVED = {"api", "blog", "collections", "docs", "join", "learn", "login", "organizations",
             "papers", "posts", "pricing", "settings", "tasks", "chat"}


@dataclass(frozen=True)
class RepoRef:
    id: str
    type: str | None = None  # None means "work it out"


def _check(name: str, original: str) -> str:
    if not _NAME.match(name) or ".." in name or "--" in name:
        raise InvalidRef(f"'{original}' is not a valid Hugging Face repo id or link.")
    return name


def parse_ref(text: str, repo_type: str | None = None) -> RepoRef:
    raw = text.strip()
    if repo_type is not None and repo_type not in REPO_TYPES:
        raise InvalidRef(f"Unknown repo type '{repo_type}'. Use model, dataset or space.")
    path, is_url = raw, False
    first = raw.split("/", 1)[0].lower()
    if "://" in raw or first in _HOSTS:
        url = urlparse(raw if "://" in raw else f"https://{raw}")
        if (url.hostname or "").lower() not in _HOSTS:
            raise InvalidRef(f"'{raw}' is not a huggingface.co link.")
        path, is_url = unquote(url.path), True
    parts = [p for p in path.split("/") if p]
    found = None
    if len(parts) > 1 and parts[0] in _PREFIX:
        found = _PREFIX[parts.pop(0)]
    if not parts or (is_url and parts[0] in _RESERVED):
        raise InvalidRef(f"'{raw}' does not point to a model, dataset or Space.")
    if is_url:
        # Links may continue with /tree/main/..., /blob/..., /discussions/3 and so on.
        single = len(parts) == 1 or parts[1] in {"tree", "blob", "resolve", "raw", "discussions",
                                                 "commits", "commit", "edit", "settings"}
        parts = parts[:1] if single else parts[:2]
        found = found or "model"
    if len(parts) > 2:
        raise InvalidRef(f"'{raw}' is not a valid Hugging Face repo id or link.")
    if found and repo_type and found != repo_type:
        raise InvalidRef(f"'{raw}' is a {found}, but you asked for a {repo_type}.")
    return RepoRef("/".join(_check(p, raw) for p in parts), repo_type or found)


def parse_username(text: str) -> str:
    raw = text.strip().lstrip("@")
    for prefix in ("https://huggingface.co/", "https://hf.co/", "huggingface.co/", "hf.co/"):
        raw = raw.removeprefix(prefix)
    return _check(raw.strip("/"), text)
