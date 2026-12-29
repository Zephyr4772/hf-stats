"""Everything about one repo, assembled from several endpoints fetched in parallel."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Any

from .client import HUB, VIEWER, HubClient
from .errors import HFStatsError, NotFound
from .refs import REPO_TYPES, RepoRef
from .schemas import (
    CommitInfo,
    Commits,
    Count,
    Discussions,
    EvalResult,
    FileGroup,
    FileInfo,
    Files,
    Item,
    Lineage,
    Linked,
    Overview,
    Parameters,
    SpaceInfo,
    Viewer,
)

_COMMON = ["author", "cardData", "createdAt", "disabled", "lastModified", "likes", "private",
           "sha", "tags", "trendingScore", "usedStorage"]
EXPAND = {
    "model": [*_COMMON, "baseModels", "childrenModelCount", "config", "downloads",
              "downloadsAllTime", "evalResults", "gated", "gguf", "library_name",
              "pipeline_tag", "safetensors"],
    "dataset": [*_COMMON, "downloads", "downloadsAllTime", "gated"],
    "space": [*_COMMON, "datasets", "models", "runtime", "sdk"],
}
ALL_SECTIONS = frozenset({"files", "commits", "discussions", "linked", "viewer", "security"})
COMPARE_SECTIONS = frozenset({"files", "commits", "discussions"})
_FILE_PAGES = 10


def expand(*fields: str) -> list[tuple[str, str]]:
    return [("expand[]", f) for f in fields]


def repo_url(repo_type: str, repo_id: str) -> str:
    return f"{HUB}/{'' if repo_type == 'model' else repo_type + 's/'}{repo_id}"


def fetch_raw(client: HubClient, ref: RepoRef) -> tuple[str, dict, list[str]]:
    """Find the repo. Without a type, ask for all three and prefer model, dataset, Space."""
    def get(repo_type: str) -> dict:
        page = client.page(f"/api/{repo_type}s/{ref.id}", expand(*EXPAND[repo_type]))
        return {**page.data, "_fetched_at": page.fetched_at}

    if ref.type:
        try:
            return ref.type, get(ref.type), []
        except NotFound as e:
            raise NotFound(f"No public {ref.type} called '{ref.id}'. "
                           "It may not exist, or it may be private.") from e
    found: dict[str, dict] = {}
    failure: HFStatsError | None = None
    with ThreadPoolExecutor(3) as pool:
        futures = {t: pool.submit(get, t) for t in REPO_TYPES}
    for repo_type, future in futures.items():
        try:
            found[repo_type] = future.result()
        except NotFound:
            pass
        except HFStatsError as e:
            failure = failure or e
    if failure and "model" not in found:
        raise failure  # we can't say "not found" if we couldn't look everywhere
    if not found:
        raise NotFound(f"No public model, dataset or Space called '{ref.id}'. "
                       "It may not exist, or it may be private.")
    first, *others = found
    return first, found[first], others


def build_overview(client: HubClient, ref: RepoRef,
                   sections: frozenset[str] = ALL_SECTIONS) -> Overview:
    repo_type, raw, others = fetch_raw(client, ref)
    out = _basics(repo_type, raw)
    out.same_id_as = others
    api = f"/api/{repo_type}s/{out.id}"
    jobs: dict[str, Any] = {
        "files": lambda: _files(client, api),
        "commits": lambda: _commits(client, api),
        "discussions": lambda: _discussions(client, api),
        "files_with_security_issues": lambda: _security(client, api),
    }
    if repo_type == "model":
        jobs["linked_spaces"] = lambda: _linked(client, "spaces", ("models", out.id))
    if repo_type == "dataset":
        jobs["linked_spaces"] = lambda: _linked(client, "spaces", ("datasets", out.id))
        jobs["linked_models"] = lambda: _linked(client, "models", ("filter", f"dataset:{out.id}"))
        jobs["viewer"] = lambda: _viewer(client, out.id)
    section_of = {"linked_spaces": "linked", "linked_models": "linked",
                  "files_with_security_issues": "security"}
    jobs = {k: v for k, v in jobs.items() if section_of.get(k, k) in sections}
    with ThreadPoolExecutor(8) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
    for name, future in futures.items():
        try:
            setattr(out, name, future.result())
        except HFStatsError as e:
            out.missing[name] = str(e)
    _check_gguf(out)
    return out


def _check_gguf(repo: Overview) -> None:
    """The Hub reads one GGUF header, sometimes a small helper file's. Spot that and say so."""
    if repo.files and repo.parameters and repo.parameters.source == "gguf":
        biggest = max((f.size for f in repo.files.largest if f.path.lower().endswith(".gguf")),
                      default=0)
        if biggest > repo.parameters.total * 5:  # even 32-bit weights take only 4 bytes each
            repo.parameters = None
            repo.missing["parameters"] = ("The Hub's count doesn't match the file sizes, so it "
                                          "probably describes a helper file.")


def _basics(repo_type: str, raw: dict) -> Overview:
    card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
    tags = [t for t in raw.get("tags") or [] if isinstance(t, str)]

    def tagged(prefix: str) -> list[str]:
        return [t[len(prefix):] for t in tags if t.startswith(prefix)]

    licenses = tagged("license:") or _strings(card.get("license"))
    out = Overview(
        id=raw["id"], type=repo_type, url=repo_url(repo_type, raw["id"]),
        fetched_at=datetime.fromtimestamp(raw["_fetched_at"], timezone.utc),
        author=raw.get("author"), created_at=raw.get("createdAt"),
        last_modified=raw.get("lastModified"), sha=raw.get("sha"),
        private=bool(raw.get("private")), gated=raw.get("gated") or False,
        disabled=bool(raw.get("disabled")),
        license=", ".join(licenses) or None,
        languages=tagged("language:") or _strings(card.get("language")),
        task=raw.get("pipeline_tag") or ", ".join(tagged("task_categories:")) or None,
        library=raw.get("library_name"), tags=tags, papers=tagged("arxiv:"),
        trained_on=tagged("dataset:") if repo_type == "model" else [],
        downloads_30d=raw.get("downloads"), downloads_all_time=raw.get("downloadsAllTime"),
        likes=raw.get("likes"), trending_score=raw.get("trendingScore"),
        storage_used=raw.get("usedStorage"),
    )
    if repo_type == "space":
        runtime = raw.get("runtime") or {}
        out.space = SpaceInfo(
            sdk=raw.get("sdk"), stage=runtime.get("stage"),
            hardware=(runtime.get("hardware") or {}).get("current"),
            models=raw.get("models") or [], datasets=raw.get("datasets") or [])
        out.missing["downloads"] = "The Hub does not publish downloads or visits for Spaces."
    else:
        for field in ("downloads_30d", "downloads_all_time"):
            if getattr(out, field) is None:
                out.missing[field] = "The Hub did not report it."
    if out.license is None:
        out.missing["license"] = "Not declared in the repo card."
    if repo_type == "model":
        out.parameters = _parameters(raw)
        if out.parameters is None:
            out.missing["parameters"] = "The repo has no safetensors or GGUF metadata to read."
        base = raw.get("baseModels") or {}
        out.lineage = Lineage(
            relation=base.get("relation"),
            base_models=[m["id"] for m in base.get("models") or [] if m.get("id")],
            children=raw.get("childrenModelCount") or {})
        out.evaluations = [_evaluation(e) for e in raw.get("evalResults") or []]
    return out


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _parameters(raw: dict) -> Parameters | None:
    config = raw.get("config") or {}
    arch = next(iter(_strings(config.get("architectures"))), None)
    weights = raw.get("safetensors") or {}
    if weights.get("total"):
        return Parameters(total=weights["total"], source="safetensors",
                          by_dtype=weights.get("parameters") or {}, architecture=arch)
    gguf = raw.get("gguf") or {}
    if gguf.get("total"):
        return Parameters(total=gguf["total"], source="gguf",
                          architecture=gguf.get("architecture") or arch,
                          context_length=gguf.get("context_length"))
    return None


def _evaluation(entry: dict) -> EvalResult:
    data = entry.get("data") or {}
    dataset = data.get("dataset") or {}
    value = data.get("value")
    return EvalResult(dataset=dataset.get("id"), task=dataset.get("task_id"),
                      value=value if isinstance(value, (int, float, str)) else None,
                      verified=bool(entry.get("verified")))


def _files(client: HubClient, api: str) -> Files:
    entries, complete = client.pages(f"{api}/tree/main", {"recursive": "true", "limit": 1000},
                                     max_pages=_FILE_PAGES)
    files = [FileInfo(path=e["path"], size=e.get("size") or 0)
             for e in entries if e.get("type") == "file"]
    groups: dict[str, list[int]] = defaultdict(list)
    for f in files:
        groups[PurePosixPath(f.path).suffix.lower() or "(none)"].append(f.size)
    by_extension = [FileGroup(extension=k, files=len(v), size=sum(v)) for k, v in groups.items()]
    size: int | None = sum(f.size for f in files)
    if not complete:
        size = client.json(f"{api}/treesize/main").get("size")
    return Files(count=Count(value=len(files), at_least=not complete), current_size=size,
                 by_extension=sorted(by_extension, key=lambda g: -g.size),
                 largest=sorted(files, key=lambda f: -f.size)[:10], complete=complete)


def _commits(client: HubClient, api: str) -> Commits:
    page = client.page(f"{api}/commits/main", {"limit": 1000})
    commits = [CommitInfo(id=c["id"], title=c.get("title") or "", date=c["date"],
                          authors=[a["user"] for a in c.get("authors") or [] if a.get("user")])
               for c in page.data]
    complete = page.next_url is None
    now = datetime.now(timezone.utc)

    def since(days: int) -> Count:
        start = now - timedelta(days=days)
        value = sum(c.date >= start for c in commits)
        return Count(value=value, at_least=not complete and value == len(commits))

    people = {a for c in commits for a in c.authors}
    return Commits(total=page.total if page.total is not None
                   else len(commits) if complete else None,
                   last_30d=since(30), last_90d=since(90), last_365d=since(365),
                   contributors=Count(value=len(people), at_least=not complete),
                   latest=commits[:10])


def _discussions(client: HubClient, api: str) -> Discussions:
    both = client.json(f"{api}/discussions", {"status": "all"})
    prs = client.json(f"{api}/discussions", {"status": "all", "type": "pull_request"})
    pr_closed = prs["numClosedDiscussions"]
    pr_open = prs["count"] - pr_closed
    closed = both["numClosedDiscussions"]
    return Discussions(open=both["count"] - closed - pr_open, closed=closed - pr_closed,
                       open_prs=pr_open, closed_prs=pr_closed)


def _security(client: HubClient, api: str) -> int:
    scan = client.json(f"{api}/scan")
    if not scan.get("scansDone"):
        raise HFStatsError("The Hub has not finished scanning this repo.")
    return len(scan.get("filesWithIssues") or [])


def item(raw: dict) -> Item:
    return Item(id=raw["id"], downloads_30d=raw.get("downloads"),
                downloads_all_time=raw.get("downloadsAllTime"), likes=raw.get("likes"))


def _linked(client: HubClient, kind: str, where: tuple[str, str]) -> Linked:
    fields = ["likes"] if kind == "spaces" else ["likes", "downloads"]
    page = client.page(f"/api/{kind}", [where, ("sort", fields[-1]), ("limit", "1000"),
                                        *expand(*fields)])
    return Linked(count=Count(value=len(page.data), at_least=page.next_url is not None),
                  top=[item(r) for r in page.data[:10]])


def _viewer(client: HubClient, repo_id: str) -> Viewer:
    try:
        data = client.json(f"{VIEWER}/size", {"dataset": repo_id}, retries=0)
    except HFStatsError as e:
        raise HFStatsError(f"The dataset viewer gave no size data: {e}") from e
    size = data.get("size") or {}
    total, configs = size.get("dataset") or {}, size.get("configs") or []
    columns = {c.get("num_columns") for c in configs}
    estimate = total.get("estimated_num_rows")
    return Viewer(rows=estimate if estimate is not None else total.get("num_rows"),
                  rows_estimated=estimate is not None,
                  columns=columns.pop() if len(columns) == 1 else None,
                  subsets=len(configs), splits=len(size.get("splits") or []),
                  complete=not (data.get("pending") or data.get("failed") or data.get("partial")))
