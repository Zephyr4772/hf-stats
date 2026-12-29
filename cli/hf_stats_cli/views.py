"""Terminal output. Unknown values print as a dash, never as zero."""

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from rich.columns import Columns
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree as RichTree

from hf_stats_core.formatting import compact, size
from hf_stats_core.schemas import (
    Comparison,
    Count,
    History,
    Linked,
    Overview,
    Profile,
    Tree,
    TreeNode,
)

DASH = "[dim]–[/]"
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_BARS = " ▁▂▃▄▅▆▇█"


def safe(text: Any) -> str:
    """Repo text is written by strangers: drop control characters and Rich markup."""
    return escape(_CONTROL.sub("", str(text)))


def _maybe(value: Any, show: Callable[[Any], str] = lambda v: safe(v)) -> str:
    return DASH if value is None or value == "" else show(value)


def _count(value: Count | None) -> str:
    return DASH if value is None else f"{value.value:,}{'+' if value.at_least else ''}"


def _ago(when: datetime) -> str:
    days = (datetime.now(timezone.utc) - when).days
    if days < 1:
        return "today"
    if days < 60:
        return f"{days}d ago"
    return f"{days // 30}mo ago" if days < 730 else f"{days / 365:.1f}y ago"


def _day(when: datetime | None) -> str:
    return DASH if when is None else f"{when:%Y-%m-%d} [dim]({_ago(when)})[/]"


def _facts(rows: list[tuple[str, str]]) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", no_wrap=True)
    table.add_column(overflow="fold")
    for row in rows:
        table.add_row(*row)
    return table


def _notes(console: Console, notes: list[str]) -> None:
    for note in notes:
        console.print(f"[dim]• {safe(note)}[/]")


def _title(repo: Overview) -> str:
    flags = [name for name, on in (("private", repo.private), ("gated", repo.gated),
                                   ("disabled", repo.disabled)) if on]
    extra = "".join(f" [yellow]{f}[/]" for f in flags)
    return f"[bold]{safe(repo.id)}[/] [dim]{repo.type}[/]{extra}"


def overview(console: Console, r: Overview) -> None:
    console.print()
    console.print(_title(r))
    console.print(f"[dim]{safe(r.url)}[/]")
    console.print()

    tiles = []
    if r.type != "space":
        tiles += [("30-day downloads", _maybe(r.downloads_30d, compact)),
                  ("all-time downloads", _maybe(r.downloads_all_time, compact))]
    tiles += [("likes", _maybe(r.likes, compact)),
              ("trending score", _maybe(r.trending_score, compact))]
    if r.type == "model":
        tiles.append(("parameters", _maybe(r.parameters and r.parameters.total, compact)))
    if r.type == "dataset":
        rows = r.viewer.rows if r.viewer else None
        mark = "" if not r.viewer else "~" if r.viewer.rows_estimated else ""
        tiles.append(("rows", _maybe(rows, lambda v: mark + compact(v))))
    tiles.append(("size", _maybe(r.files and r.files.current_size, size)))
    console.print(Columns([Panel(f"[bold cyan]{value}[/]\n[dim]{name}[/]", padding=(0, 1))
                           for name, value in tiles]))

    about = [("Author", _maybe(r.author)), ("Created", _day(r.created_at)),
             ("Updated", _day(r.last_modified)), ("License", _maybe(r.license)),
             ("Task", _maybe(r.task)), ("Library", _maybe(r.library)),
             ("Languages", _maybe(_short(r.languages, 8)))]
    if r.type == "space":
        about = [row for row in about if row[0] not in {"Task", "Library", "Languages"}]
    if r.type == "dataset":
        about = [row for row in about if row[0] != "Library"]
    if p := r.parameters:
        types = ", ".join(f"{safe(k)} {compact(v)}" for k, v in p.by_dtype.items())
        about += [("Architecture", _maybe(p.architecture)),
                  ("Weights", f"{p.total:,} from {p.source}{f' ({types})' if types else ''}")]
        if p.context_length:
            about.append(("Context", f"{p.context_length:,} tokens"))
    if s := r.space:
        about += [("SDK", _maybe(s.sdk)), ("Status", _maybe(s.stage)),
                  ("Hardware", _maybe(s.hardware)), ("Uses", f"{len(s.models):,} models, "
                                                             f"{len(s.datasets):,} datasets")]
    if v := r.viewer:
        about.append(("Table", f"{v.subsets:,} subsets, {v.splits:,} splits, "
                               f"{_maybe(v.columns)} columns"))

    activity = []
    if c := r.commits:
        activity += [("Commits", _maybe(c.total, lambda n: f"{n:,}")),
                     ("Last 30 / 90 / 365d", " / ".join(map(_count, (c.last_30d, c.last_90d,
                                                                    c.last_365d)))),
                     ("Contributors", _count(c.contributors))]
    if d := r.discussions:
        activity += [("Discussions", f"{d.open:,} open, {d.closed:,} closed"),
                     ("Pull requests", f"{d.open_prs:,} open, {d.closed_prs:,} closed")]
    if r.linked_spaces:
        activity.append(("Spaces using it", _count(r.linked_spaces.count)))
    if r.linked_models:
        activity.append(("Models trained on it", _count(r.linked_models.count)))
    if r.lineage:
        lineage = r.lineage
        if lineage.base_models:
            relation = safe(lineage.relation or "derived")
            activity.append(("Built from", f"{safe(_short(lineage.base_models, 3))} "
                                           f"[dim]({relation})[/]"))
        built = ", ".join(f"{n:,} {safe(k)}" for k, n in lineage.children.items() if n)
        activity.append(("Built on it", built or "none declared"))
    if r.papers:
        activity.append(("Papers", safe(_short([f"arXiv:{p}" for p in r.papers], 4))))
    if r.trained_on:
        activity.append(("Trained on", safe(_short(r.trained_on, 4))))
    if r.files_with_security_issues is not None:
        n = r.files_with_security_issues
        activity.append(("Security scan", f"[red]{n} files flagged[/]" if n else "no issues"))
    panels = [Panel(_facts(about), title="About", title_align="left"),
              Panel(_facts(activity), title="Activity", title_align="left")]
    if console.width >= 110:
        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(*panels)
        console.print(grid)
    else:
        console.print(Group(*panels))

    if r.files:
        _file_table(console, r)
    if r.evaluations:
        table = Table(title="Evaluation results", title_justify="left", box=None)
        table.add_column("Dataset")
        table.add_column("Score", justify="right")
        table.add_column("Verified")
        for e in r.evaluations[:10]:
            table.add_row(_maybe(e.task or e.dataset), _maybe(e.value),
                          "yes" if e.verified else "[dim]no[/]")
        console.print(table)
    if r.commits and r.commits.latest:
        # Rich shrinks every column when space is short, so size the text ones to spare the date.
        spare = max(20, console.width - 16)
        by = min(24, spare // 3)
        table = Table(title="Latest commits", title_justify="left", box=None, show_header=False)
        table.add_column(style="dim", no_wrap=True)
        table.add_column(no_wrap=True, overflow="ellipsis", max_width=min(70, spare - by))
        table.add_column(style="dim", no_wrap=True, overflow="ellipsis", max_width=by)
        for commit in r.commits.latest[:5]:
            table.add_row(f"{commit.date:%Y-%m-%d}", safe(commit.title),
                          safe(", ".join(commit.authors)))
        console.print(table)
    console.print()
    notes = [f"{name.replace('_', ' ')}: {why}" for name, why in r.missing.items()]
    if r.same_id_as:
        notes.append(f"There is also a {' and a '.join(r.same_id_as)} with this id. "
                     "Use --type to see it.")
    if r.storage_used is not None and r.files and r.files.current_size is not None:
        notes.append(f"Storage including old versions, as the Hub reports it: "
                     f"{size(r.storage_used)}.")
    if r.viewer and not r.viewer.complete:
        notes.append("The dataset viewer has not processed every part, so rows may be low.")
    if r.type != "space":
        notes.append("Downloads count requests, not people.")
    _notes(console, notes)


def _short(values: list[str], limit: int) -> str:
    more = f" +{len(values) - limit} more" if len(values) > limit else ""
    return ", ".join(values[:limit]) + more


def _file_table(console: Console, r: Overview) -> None:
    files = r.files
    if not files or not files.by_extension:
        return
    total = sum(g.size for g in files.by_extension)
    table = Table(title=f"Files ({_count(files.count)})", title_justify="left", box=None)
    table.add_column("Type")
    table.add_column("Files", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Share")
    for group in files.by_extension[:6]:
        share = group.size / total if total else 0
        table.add_row(safe(group.extension), f"{group.files:,}", size(group.size),
                      f"[dim]{share:4.0%}[/] [cyan]{'█' * round(share * 20)}[/]")
    console.print(table)
    if not files.complete:
        console.print("[dim]Breakdown covers only the files listed, not the whole repo.[/]")


_METRICS = {
    "downloads": ("Downloads per day", lambda p: p.downloads_per_day),
    "monthly": ("Rolling 30-day downloads", lambda p: p.downloads_30d),
    "total": ("All-time downloads", lambda p: p.downloads_all_time),
    "likes": ("Likes", lambda p: p.likes),
}


def history(console: Console, h: History, metric: str | None = None) -> None:
    if metric is None:
        metric = next((m for m in ("downloads", "monthly", "likes")
                       if any(_METRICS[m][1](p) is not None for p in h.points)), "likes")
    title, pick = _METRICS[metric]
    first, last = h.points[0], h.points[-1]
    console.print()
    console.print(f"[bold]{safe(h.id)}[/] [dim]{h.type}[/]")
    console.print(f"{title}, {first.day} to {last.day}\n")
    by_day: dict[Any, tuple[float, bool]] = {}
    for point in h.points:
        value = pick(point)
        if value is None:
            continue
        # A per-day average stands for every day of the gap it covers.
        spread = point.span_days if metric == "downloads" and point.span_days else 1
        for back in range(spread):
            day = point.day - timedelta(days=back)
            if day >= first.day:
                by_day[day] = (value, point.estimated and metric == "downloads")
    if by_day:
        console.print(_chart(by_day, first.day, (last.day - first.day).days + 1,
                             max(20, min(console.width - 12, 100)), metric == "downloads"))
    else:
        console.print(f"[dim]No {title.lower()} in this period.[/]")
    console.print()
    rows = [("Latest snapshot", str(last.day))]
    if h.type != "space":
        rows += [("30-day downloads", _maybe(last.downloads_30d, lambda n: f"{n:,}")),
                 ("All-time downloads", _maybe(last.downloads_all_time, lambda n: f"{n:,}")),
                 ("Gained in this period", _maybe(h.downloads_gained, lambda n: f"{n:+,}"))]
    rows += [("Likes", _maybe(last.likes, lambda n: f"{n:,}")),
             ("Likes gained", _maybe(h.likes_gained, lambda n: f"{n:+,}"))]
    console.print(_facts(rows))
    console.print()
    _notes(console, [f"Source: {h.source} ({h.source_url})", *h.notes])


def _chart(by_day: dict, start: Any, days: int, width: int, from_zero: bool) -> Text:
    width = min(width, days)
    buckets: list[tuple[float, bool] | None] = []
    for i in range(width):
        window = range(i * days // width, max((i + 1) * days // width, i * days // width + 1))
        found = [by_day[d] for d in (start + timedelta(days=n) for n in window) if d in by_day]
        buckets.append((sum(v for v, _ in found) / len(found), any(e for _, e in found))
                       if found else None)
    values = [b[0] for b in buckets if b]
    high = max(values)
    low = 0 if from_zero else min(values)
    if high == low:
        low = 0 if high else -1
    if not from_zero and low:
        low -= (high - low) * 0.1  # keep the smallest value visible above the axis
    height, out = 8, Text()
    for row in range(height, 0, -1):
        label = compact(high) if row == height else compact(low) if row == 1 else ""
        out.append(f"{label:>8} ", style="dim")
        out.append("│", style="dim")
        for bucket in buckets:
            if bucket is None:
                out.append("·" if row == 1 else " ", style="dim")
                continue
            level = (bucket[0] - low) / (high - low) * height - (row - 1)
            eighths = max(0, min(8, round(level * 8)))
            out.append(_BARS[eighths], style="yellow" if bucket[1] else "cyan")
        out.append("\n")
    out.append(" " * 9 + "└" + "─" * width, style="dim")
    if any(b and b[1] for b in buckets):
        out.append("\n" + " " * 10 + "■", style="yellow")
        out.append(" includes estimated days", style="dim")
    if not all(buckets):
        out.append("\n" + " " * 10 + "· no data", style="dim")
    return out


def comparison(console: Console, c: Comparison) -> None:
    table = Table(title="Comparison", title_justify="left")
    table.add_column("")
    for repo in c.repos:
        table.add_column(f"{safe(repo.id)}\n[dim]{repo.type}[/]", justify="right",
                         overflow="fold")
    numeric: list[tuple[str, Callable[[Overview], Any], Callable[[Any], str]]] = [
        ("30-day downloads", lambda r: r.downloads_30d, compact),
        ("All-time downloads", lambda r: r.downloads_all_time, compact),
        ("Likes", lambda r: r.likes, compact),
        ("Trending score", lambda r: r.trending_score, compact),
        ("Parameters", lambda r: r.parameters and r.parameters.total, compact),
        ("Size", lambda r: r.files and r.files.current_size, size),
        ("Commits", lambda r: r.commits and r.commits.total, lambda n: f"{n:,}"),
        ("Open discussions", lambda r: r.discussions and r.discussions.open, lambda n: f"{n:,}"),
        ("Open pull requests", lambda r: r.discussions and r.discussions.open_prs,
         lambda n: f"{n:,}"),
        ("Models built on it", lambda r: r.lineage and sum(r.lineage.children.values()),
         lambda n: f"{n:,}"),
    ]
    for name, pick, show in numeric:
        values = [pick(r) for r in c.repos]
        if all(v is None for v in values):
            continue
        best = max(v for v in values if v is not None)
        highlight = name in {"30-day downloads", "All-time downloads", "Likes", "Trending score"}
        table.add_row(name, *(DASH if v is None else f"[bold cyan]{show(v)}[/]"
                              if highlight and v == best and values.count(v) == 1 else show(v)
                              for v in values))
    for name, text in (("License", lambda r: r.license), ("Task", lambda r: r.task)):
        table.add_row(name, *(_maybe(text(r)) for r in c.repos))
    table.add_row("Created", *(_maybe(r.created_at, lambda d: f"{d:%Y-%m-%d}") for r in c.repos))
    table.add_row("Updated", *(_maybe(r.last_modified, lambda d: f"{d:%Y-%m-%d}")
                               for r in c.repos))
    console.print()
    console.print(table)
    _notes(console, ["A dash means the figure is not available for that repo.",
                     *(f"{r.id}: {k.replace('_', ' ')}: {v}" for r in c.repos
                       for k, v in r.missing.items() if k in {"files", "commits", "discussions"})])


def _node(n: TreeNode) -> str:
    stats = []
    if n.downloads_30d is not None:
        stats.append(f"{compact(n.downloads_30d)}/mo")
    if n.likes is not None:
        stats.append(f"♥ {compact(n.likes)}")
    return f"{safe(n.id)}{'  [dim]' + '  '.join(stats) + '[/]' if stats else ''}"


def tree(console: Console, t: Tree) -> None:
    console.print()
    if t.parents:
        above = RichTree("[bold]Built from[/]")

        def climb(branch: RichTree, nodes: list[TreeNode]) -> None:
            for node in nodes:
                climb(branch.add(f"{_node(node)} [dim]({safe(node.relation or 'derived')})[/]"),
                      node.children)

        climb(above, t.parents)
        console.print(above)
        console.print()
    root = RichTree(f"[bold cyan]{_node(t.root)}[/]")

    def descend(branch: RichTree, node: TreeNode) -> None:
        for relation, count in sorted(node.child_counts.items(), key=lambda kv: -kv[1]):
            if not count:
                continue
            shown = [c for c in node.children if c.relation == relation]
            group = branch.add(f"[yellow]{safe(relation)}[/] [dim]({count:,})[/]")
            for child in shown:
                descend(group.add(_node(child)), child)

    descend(root, t.root)
    console.print(root)
    if not any(t.root.child_counts.values()):
        console.print("[dim]Nothing linked to it yet.[/]")
    console.print()
    _notes(console, t.notes)


def profile(console: Console, p: Profile) -> None:
    console.print()
    name = f"{safe(p.full_name)} [dim]@{safe(p.name)}[/]" if p.full_name else safe(p.name)
    console.print(f"[bold]{name}[/] [dim]{p.kind}[/]")
    console.print(f"[dim]{safe(p.url)}[/]\n")
    tiles = [("30-day downloads", compact(p.downloads_30d)),
             ("all-time downloads", compact(p.downloads_all_time)),
             ("likes received", compact(p.likes)), ("followers", _maybe(p.followers, compact)),
             ("models", _count(p.models.count)), ("datasets", _count(p.datasets.count)),
             ("Spaces", _count(p.spaces.count))]
    console.print(Columns([Panel(f"[bold cyan]{value}[/]\n[dim]{label}[/]", padding=(0, 1))
                           for label, value in tiles]))
    sections: tuple[tuple[str, Linked], ...] = (
        ("Models", p.models), ("Datasets", p.datasets), ("Spaces", p.spaces))
    for title, linked in sections:
        if not linked.top:
            continue
        table = Table(title=f"Top {title}", title_justify="left", box=None)
        table.add_column("Repo", overflow="fold", min_width=36)
        if title != "Spaces":
            table.add_column("30 days", justify="right")
            table.add_column("All time", justify="right")
        table.add_column("Likes", justify="right")
        for i in linked.top[:5]:
            cells = [safe(i.id)]
            if title != "Spaces":
                cells += [_maybe(i.downloads_30d, compact), _maybe(i.downloads_all_time, compact)]
            table.add_row(*cells, _maybe(i.likes, compact))
        console.print(table)
        console.print()
    notes = list(p.notes)
    if p.includes_private:
        notes.append("Includes private repos, because your token can see them.")
    _notes(console, notes)
