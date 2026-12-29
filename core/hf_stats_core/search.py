"""Finding repos by name, task, size and licence."""

import re

from .client import HubClient
from .errors import HFStatsError
from .overview import expand
from .refs import REPO_TYPES
from .schemas import Found, FoundRepo

SORTS = {"trending": "trendingScore", "downloads": "downloads", "likes": "likes",
         "new": "createdAt"}
MAX_RESULTS = 50
_AMOUNT = re.compile(r"^\d+(\.\d+)?[KMBT]?$", re.IGNORECASE)


def find(client: HubClient, query: str | None = None, repo_type: str = "model",
         sort: str = "trending", task: str | None = None, license: str | None = None,
         min_params: str | None = None, max_params: str | None = None, gguf: bool = False,
         limit: int = 15) -> Found:
    if repo_type not in REPO_TYPES or sort not in SORTS or not 1 <= limit <= MAX_RESULTS:
        raise HFStatsError(f"Use a type from {', '.join(REPO_TYPES)}, a sort from "
                           f"{', '.join(SORTS)} and a limit from 1 to {MAX_RESULTS}.")
    if repo_type != "model" and (min_params or max_params or gguf):
        raise HFStatsError("Size and GGUF filters only apply to models.")
    if gguf and (min_params or max_params):
        raise HFStatsError("GGUF repos often report the wrong size, so they can't be filtered by "
                           "it. Leave out the GGUF filter, then use 'pick' to find a GGUF file.")
    if repo_type == "space" and (task or license):
        raise HFStatsError("Task and licence filters only apply to models and datasets.")
    if repo_type == "space" and query and sort != "trending":
        raise HFStatsError("Space searches come back best match first and can't be sorted.")
    notes: list[str] = []
    if repo_type == "space" and query:
        rows = client.json("/api/spaces/semantic-search", {"q": query}, ttl=300)[:limit]
        notes.append("Spaces are matched by what they do, best match first.")
        return Found(type=repo_type, repos=[_found(r) for r in rows], notes=notes)

    params: list[tuple[str, str]] = [("sort", SORTS[sort]), ("limit", str(limit))]
    fields = ["likes", "createdAt", "tags"]
    if query:
        params.append(("search", query))
        notes.append("The Hub matches names here, not descriptions.")
    if license:
        params.append(("filter", f"license:{license.lower()}"))
    if task:
        params.append(("pipeline_tag", task) if repo_type == "model"
                      else ("filter", f"task_categories:{task}"))
    if repo_type != "space":
        fields += ["downloads", "gated"]
    if repo_type == "model":
        fields += ["pipeline_tag", "safetensors"]
        if gguf:
            params.append(("filter", "gguf"))
        bounds = [f"{name}:{_amount(value)}" for name, value in
                  (("min", min_params), ("max", max_params)) if value]
        if bounds:
            params.append(("num_parameters", ",".join(bounds)))
            params[1] = ("limit", str(limit * 4))  # leaves room for the ones dropped below
            notes.append("Models that don't reliably report their size are left out.")
    rows = client.json(f"/api/{repo_type}s", [*params, *expand(*fields)], ttl=300)
    if min_params or max_params:
        # The Hub also matches GGUF headers here, which can put a 35B model under "max 3B".
        rows = [r for r in rows if (r.get("safetensors") or {}).get("total")][:limit]
    return Found(type=repo_type, repos=[_found(r) for r in rows], notes=notes)


def _amount(value: str) -> str:
    if not _AMOUNT.match(value.strip()):
        raise HFStatsError(f"'{value}' is not a size. Write it like 500M, 7B or 1.5B.")
    return value.strip().upper()


def _found(raw: dict) -> FoundRepo:
    tags = [t for t in raw.get("tags") or [] if isinstance(t, str)]
    license = next((t.removeprefix("license:") for t in tags if t.startswith("license:")), None)
    task = raw.get("pipeline_tag") or next(
        (t.removeprefix("task_categories:") for t in tags if t.startswith("task_categories:")),
        None)
    return FoundRepo(id=raw["id"], downloads_30d=raw.get("downloads"), likes=raw.get("likes"),
                     task=task, license=license, created_at=raw.get("createdAt"),
                     gated=bool(raw.get("gated")),
                     # GGUF headers sometimes describe a helper file, so only trust safetensors.
                     parameters=(raw.get("safetensors") or {}).get("total"))
