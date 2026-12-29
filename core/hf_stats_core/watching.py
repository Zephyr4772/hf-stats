"""A personal watchlist: what changed in the repos you follow since you last looked.

It lives in one file on this computer. One snapshot is kept per repo per day.
"""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from platformdirs import user_data_dir

from .client import HubClient
from .errors import HFStatsError, NotFound
from .overview import build_overview
from .refs import RepoRef
from .schemas import Change, Overview, Snapshot, Watched, WatchReport

MAX_REPOS = 40
_KEEP = 400
_SECTIONS = frozenset({"commits", "discussions"})
_COUNTS = ("downloads_all_time", "downloads_30d", "likes", "commits", "discussions",
           "derived_models")


class Watchlist:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or os.environ.get("HF_STATS_WATCHLIST")
                         or Path(user_data_dir("hf-stats", appauthor=False)) / "watchlist.json")

    def load(self) -> dict[str, list[Snapshot]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return {key: [Snapshot(**s) for s in rows] for key, rows in raw["repos"].items()}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            # Never replace a file we can't read: it is the user's only copy.
            raise HFStatsError(f"Your watchlist can't be read: {self.path}. "
                               "Fix or move that file, then try again.") from e

    def save(self, repos: dict[str, list[Snapshot]]) -> None:
        body = {"version": 1, "repos": {key: [s.model_dump(mode="json") for s in rows[-_KEEP:]]
                                        for key, rows in repos.items()}}
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(body, f, indent=1)
            os.replace(tmp, self.path)
        except OSError as e:
            if tmp:
                Path(tmp).unlink(missing_ok=True)
            raise HFStatsError(f"Could not save your watchlist to {self.path}.") from e


def add(client: HubClient, store: Watchlist, refs: list[RepoRef]) -> WatchReport:
    repos = store.load()
    fresh = [build_overview(client, ref, _SECTIONS) for ref in refs]
    for repo in fresh:
        repos.setdefault(f"{repo.type}:{repo.id}", [_snapshot(repo)])
    if len(repos) > MAX_REPOS:
        raise HFStatsError(f"A watchlist holds up to {MAX_REPOS} repos.")
    store.save(repos)
    return WatchReport(repos=[Watched(id=r.id, type=r.type, now=_snapshot(r)) for r in fresh],
                       notes=[f"Watching {len(repos)}. Run 'hf-stats watch' to see changes."])


def remove(store: Watchlist, refs: list[RepoRef]) -> WatchReport:
    repos = store.load()
    gone = []
    for ref in refs:
        keys = [k for k in repos if k.split(":", 1)[1].lower() == ref.id.lower()
                and ref.type in (None, k.split(":", 1)[0])]
        if not keys:
            raise NotFound(f"'{ref.id}' is not on your watchlist.")
        for key in keys:
            del repos[key]
            gone.append(key.split(":", 1)[1])
    store.save(repos)
    return WatchReport(notes=[f"Stopped watching {', '.join(gone)}. {len(repos)} left."])


def check(client: HubClient, store: Watchlist) -> WatchReport:
    repos = store.load()

    def look(key: str) -> Watched:
        repo_type, repo_id = key.split(":", 1)
        try:
            repo = build_overview(client, RepoRef(repo_id, repo_type), _SECTIONS)
        except HFStatsError as e:
            return Watched(id=repo_id, type=repo_type, error=str(e))
        return _compare(repo, repos[key])

    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(look, repos))
    today = datetime.now(timezone.utc).date()
    for key, result in zip(list(repos), results, strict=True):
        if result.now and all(s.at.date() != today for s in repos[key]):
            repos[key].append(result.now)
    if repos:
        store.save(repos)
    return WatchReport(repos=results, notes=[] if repos else [
        "Your watchlist is empty. Add a repo with: hf-stats watch owner/repo"])


def _snapshot(repo: Overview) -> Snapshot:
    d = repo.discussions
    return Snapshot(
        at=datetime.now(timezone.utc), downloads_30d=repo.downloads_30d,
        downloads_all_time=repo.downloads_all_time, likes=repo.likes,
        commits=repo.commits.total if repo.commits else None,
        discussions=d.open + d.closed + d.open_prs + d.closed_prs if d else None,
        derived_models=sum(repo.lineage.children.values()) if repo.lineage else None)


def _compare(repo: Overview, history: list[Snapshot]) -> Watched:
    now = _snapshot(repo)
    # Compare with the last earlier day, so a second look today doesn't wipe the changes.
    earlier = [s for s in history if s.at.date() < now.at.date()] or history[:1]
    out = Watched(id=repo.id, type=repo.type, now=now)
    if not earlier:
        return out
    before = earlier[-1]
    out.since = before.at
    for field in _COUNTS:
        old, new = getattr(before, field), getattr(now, field)
        if old is not None and new is not None and old != new:
            out.changes.append(Change(what=field, before=old, after=new))
    if repo.commits:
        out.new_commits = [c for c in repo.commits.latest if c.date > before.at]
    return out
