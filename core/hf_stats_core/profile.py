"""Totals across everything a user or organization has published."""

from concurrent.futures import ThreadPoolExecutor

from .client import HUB, HubClient
from .errors import HFStatsError, NotFound
from .overview import expand, item
from .schemas import Count, Linked, Profile

_PAGES = 10


def build_profile(client: HubClient, name: str, top: int = 10) -> Profile:
    kind = "user"
    try:
        about = client.json(f"/api/users/{name}/overview")
    except NotFound:
        kind = "org"
        try:
            about = client.json(f"/api/organizations/{name}/overview")
        except NotFound as e:
            raise NotFound(f"No user or organization called '{name}'.") from e
    name = about.get("name") or about.get("user") or name

    def listing(repo_kind: str) -> tuple[list[dict], bool]:
        fields = ["likes", "private"]
        if repo_kind != "spaces":
            fields += ["downloads", "downloadsAllTime"]
        return client.pages(f"/api/{repo_kind}", [("author", name), ("limit", "1000"),
                                                  *expand(*fields)], max_pages=_PAGES)

    with ThreadPoolExecutor(3) as pool:
        models, datasets, spaces = pool.map(listing, ("models", "datasets", "spaces"))
    everything = [*models[0], *datasets[0], *spaces[0]]
    downloadable = [*models[0], *datasets[0]]
    notes = ["Download totals add up models and datasets. They count requests, not people."]
    if not all(complete for _, complete in (models, datasets, spaces)):
        notes.append("This account has more repos than we list, so totals are minimums.")
    unknown = sum(r.get("downloads") is None or r.get("downloadsAllTime") is None
                  for r in downloadable)
    if unknown:
        notes.append(f"{unknown} repos did not report downloads and are left out of the totals.")

    def linked(result: tuple[list[dict], bool], key: str) -> Linked:
        rows, complete = result
        ranked = sorted(rows, key=lambda r: (-(r.get(key) or 0), r["id"]))
        return Linked(count=Count(value=len(rows), at_least=not complete),
                      top=[item(r) for r in ranked[:top]])

    return Profile(
        name=name, kind=kind, full_name=about.get("fullname"), url=f"{HUB}/{name}",
        followers=about.get("numFollowers"),
        includes_private=any(r.get("private") for r in everything),
        orgs=[o["name"] for o in about.get("orgs") or [] if o.get("name")],
        models=linked(models, "downloads"), datasets=linked(datasets, "downloads"),
        spaces=linked(spaces, "likes"),
        downloads_30d=sum(r.get("downloads") or 0 for r in downloadable),
        downloads_all_time=sum(r.get("downloadsAllTime") or 0 for r in downloadable),
        likes=sum(r.get("likes") or 0 for r in everything), notes=notes)


def token_owner(client: HubClient) -> str:
    if not client.token:
        raise HFStatsError("Give a username, or set HF_TOKEN to use your own account.")
    try:
        return client.json("/api/whoami-v2")["name"]
    except NotFound as e:
        raise HFStatsError("The Hub rejected your token. Check HF_TOKEN.") from e
