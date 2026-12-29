"""The one object front ends use."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from . import search, watching
from .badge import make_badge
from .cache import Cache
from .client import HubClient, find_token
from .context import CONTEXT
from .errors import HFStatsError, NoHistory
from .history import fetch_history
from .lineage import MAX_DEPTH, build_tree
from .overview import COMPARE_SECTIONS, build_overview, fetch_raw
from .picker import pick
from .profile import build_profile, token_owner
from .refs import parse_ref, parse_username
from .runnable import runnable
from .schemas import (
    Badge,
    Comparison,
    Found,
    History,
    Overview,
    Pick,
    Profile,
    Runnable,
    Tree,
    WatchReport,
)

MAX_COMPARE = 5


class HFStats:
    def __init__(self, token: str | None = None, use_local_token: bool = False,
                 cache: Cache | None = None, transport: httpx.BaseTransport | None = None,
                 watchlist: watching.Watchlist | None = None):
        """`use_local_token` reads HF_TOKEN or the `hf auth login` token on this machine."""
        if token is None and use_local_token:
            token = find_token()
        self.client = HubClient(token, cache, transport)
        self.watchlist = watchlist or watching.Watchlist()

    def __enter__(self) -> "HFStats":
        return self

    def __exit__(self, *_: object) -> None:
        self.client.close()

    def show(self, repo: str, repo_type: str | None = None) -> Overview:
        return build_overview(self.client, parse_ref(repo, repo_type))

    def history(self, repo: str, repo_type: str | None = None, days: int | None = 90,
                third_party: bool = True) -> History:
        found_type, raw, _ = fetch_raw(self.client, parse_ref(repo, repo_type))
        if raw.get("private"):  # public data can't cover it, and its name is nobody's business
            raise NoHistory(f"'{raw['id']}' is private, and history only covers public repos.")
        return fetch_history(self.client, found_type, raw["id"], days, third_party)

    def compare(self, repos: list[str], repo_type: str | None = None, days: int | None = None,
                third_party: bool = True) -> Comparison:
        """With `days`, also fetch each repo's history."""
        if not 2 <= len(repos) <= MAX_COMPARE:
            raise HFStatsError(f"Compare takes 2 to {MAX_COMPARE} repos.")
        refs = [parse_ref(r, repo_type) for r in repos]
        with ThreadPoolExecutor(len(refs)) as pool:
            result = Comparison(repos=list(pool.map(
                lambda r: build_overview(self.client, r, COMPARE_SECTIONS), refs)))
        for repo in result.repos if days else []:
            try:
                if repo.private:
                    raise NoHistory("private repos have no public history.")
                result.histories.append(
                    fetch_history(self.client, repo.type, repo.id, days, third_party))
            except HFStatsError as e:
                result.histories.append(None)
                result.notes.append(f"{repo.id}: {e}")
        return result

    def find(self, query: str | None = None, **filters: Any) -> Found:
        return search.find(self.client, query, **filters)

    def pick(self, repo: str, ram: int | None = None, vram: int | None = None,
             offload: bool = False, context: int = CONTEXT) -> Pick:
        return pick(self.client, parse_ref(repo, "model"), ram, vram, offload, context)

    def runnable(self, kind: str, ram: int | None, vram: int | None = None,
                 **options: Any) -> Runnable:
        """Popular models of one kind, judged against this much memory."""
        return runnable(self.client, kind, ram, vram, **options)

    def watch(self, repos: list[str] | None = None, repo_type: str | None = None) -> WatchReport:
        """Add repos to the watchlist, or with none given, report what changed."""
        if repos:
            return watching.add(self.client, self.watchlist,
                                [parse_ref(r, repo_type) for r in repos])
        return watching.check(self.client, self.watchlist)

    def unwatch(self, repos: list[str], repo_type: str | None = None) -> WatchReport:
        return watching.remove(self.watchlist, [parse_ref(r, repo_type) for r in repos])

    def tree(self, repo: str, repo_type: str | None = None, top: int = 5,
             depth: int = 1) -> Tree:
        if not 1 <= depth <= MAX_DEPTH or not 1 <= top <= 10:
            raise HFStatsError(f"Depth must be 1 to {MAX_DEPTH} and top 1 to 10.")
        return build_tree(self.client, parse_ref(repo, repo_type), top, depth)

    def profile(self, username: str | None = None) -> Profile:
        name = parse_username(username) if username else token_owner(self.client)
        return build_profile(self.client, name)

    def badge(self, repo: str, repo_type: str | None = None, metric: str = "downloads",
              label: str | None = None) -> Badge:
        sections = frozenset({"files"} if metric in ("size", "params") else ())
        overview = build_overview(self.client, parse_ref(repo, repo_type), sections)
        return make_badge(overview, metric, label)
