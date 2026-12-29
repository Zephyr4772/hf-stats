"""The one object front ends use."""

from concurrent.futures import ThreadPoolExecutor

import httpx

from .badge import make_badge
from .cache import Cache
from .client import HubClient, find_token
from .errors import HFStatsError, NoHistory
from .history import fetch_history
from .lineage import MAX_DEPTH, build_tree
from .overview import COMPARE_SECTIONS, build_overview, fetch_raw
from .profile import build_profile, token_owner
from .refs import parse_ref, parse_username
from .schemas import Badge, Comparison, History, Overview, Profile, Tree

MAX_COMPARE = 5


class HFStats:
    def __init__(self, token: str | None = None, use_local_token: bool = False,
                 cache: Cache | None = None, transport: httpx.BaseTransport | None = None):
        """`use_local_token` reads HF_TOKEN or the `hf auth login` token on this machine."""
        if token is None and use_local_token:
            token = find_token()
        self.client = HubClient(token, cache, transport)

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

    def compare(self, repos: list[str], repo_type: str | None = None) -> Comparison:
        if not 2 <= len(repos) <= MAX_COMPARE:
            raise HFStatsError(f"Compare takes 2 to {MAX_COMPARE} repos.")
        refs = [parse_ref(r, repo_type) for r in repos]
        with ThreadPoolExecutor(len(refs)) as pool:
            return Comparison(repos=list(pool.map(
                lambda r: build_overview(self.client, r, COMPARE_SECTIONS), refs)))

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
        sections = frozenset({"files"} if metric == "size" else ())
        overview = build_overview(self.client, parse_ref(repo, repo_type), sections)
        return make_badge(overview, metric, label)
