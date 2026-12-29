"""Terminal output. Unknown values print as a dash, never as zero."""

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from rich import box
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
    Found,
    History,
    Linked,
    Overview,
    Pick,
    Profile,
    Runnable,
    RunnableModel,
    Tree,
    TreeNode,
    Trend,
    WatchReport,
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
    more = ["history", "tree", "compare", *(["pick"] if r.type == "model" else []), "watch"]
    console.print(f"[dim]See also:[/] {', '.join(more)}. [dim]Examples:[/] hf-stats help")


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
    if h.trend:
        rows.append(("Last 30 days", _trend(h.trend)))
    if h.milestones:
        rows.append(("Milestones", ", ".join(f"{compact(m.downloads)} by {m.day}"
                                             for m in h.milestones[-3:])))
    console.print(_facts(rows))
    console.print()
    _notes(console, [f"Source: {h.source} ({h.source_url})", *h.notes])


def _trend(t: Trend) -> str:
    rate = f"{compact(t.recent_per_day)} downloads a day"
    if t.change is None:
        return f"{rate}, none in the 30 days before"
    if abs(t.change) < 0.005:
        return f"{rate}, the same as the 30 days before"
    color, word = ("green", "up") if t.change > 0 else ("red", "down")
    return f"{rate}, [{color}]{word} {abs(t.change):.0%}[/] on the 30 days before"


def _spark(h: History, width: int = 24) -> str:
    """Downloads per day, scaled to this repo's own peak. Gaps stay blank."""
    first, days = h.points[0].day, (h.points[-1].day - h.points[0].day).days + 1
    width = min(width, days)
    cells: list[list[float]] = [[] for _ in range(width)]
    for p in h.points:
        if p.downloads_per_day is not None:
            for back in range(p.span_days or 1):
                index = ((p.day - first).days - back) * width // days
                if index >= 0:
                    cells[index].append(p.downloads_per_day)
    means = [sum(c) / len(c) if c else None for c in cells]
    high = max((m for m in means if m), default=0)
    return "".join(" " if m is None else _BARS[max(1, round(m / high * 8)) if high else 1]
                   for m in means)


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
    if any(c.histories):
        lines = Table(title="Downloads over time", title_justify="left", box=None)
        lines.add_column("Repo", overflow="fold")
        lines.add_column("Per day", no_wrap=True)
        lines.add_column("Gained", justify="right", no_wrap=True)
        lines.add_column("30-day trend", justify="right", no_wrap=True)
        for repo, h in zip(c.repos, c.histories, strict=True):
            change = h.trend.change if h and h.trend else None
            lines.add_row(safe(repo.id), f"[cyan]{_spark(h)}[/]" if h else DASH,
                          _maybe(h and h.downloads_gained, compact),
                          DASH if change is None else
                          f"[{'green' if change >= 0 else 'red'}]{change:+.0%}[/]")
        console.print()
        console.print(lines)
        console.print("[dim]Each line is scaled to its own peak, so compare shapes, "
                      "not heights.[/]")
        console.print()
    _notes(console, c.notes)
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


_GUIDE = (
    ("Find something", (
        ("fits", "What your computer can run: chat, image, video and more"),
        ("fits image --20", "The top 20 image models for your computer"),
        ("find whisper", "Search by name"),
        ("find --task text-generation --max-params 7B", "Trending models up to a size"),
        ("find remove background --type space", "Free apps, by what they do"))),
    ("Decide", (
        ("pick Qwen/Qwen2.5-7B-Instruct", "Which file to download, and how to run it"),
        ("compare gpt2 Qwen/Qwen3-0.6B --days 90", "Side by side, and over time"))),
    ("Look closer", (
        ("Qwen/Qwen3-0.6B", "Everything about one repo"),
        ("history Qwen/Qwen3-0.6B", "Downloads and likes over time"),
        ("tree Qwen/Qwen3-0.6B", "What it came from and what was built on it"))),
    ("Follow and share", (
        ("watch Qwen/Qwen3-0.6B", "Follow a repo"),
        ("watch", "What changed since you last looked"),
        ("me Qwen", "Totals for a user or organization"),
        ("badge gpt2 -o badge.svg", "A badge image for a README"))),
)


def guide(console: Console) -> None:
    console.print()
    for title, rows in _GUIDE:
        console.print(f"[bold]{title}[/]")
        for command, what in rows:
            console.print(f"  [cyan]hf-stats {command}[/]\n      [dim]{what}[/]")
        console.print()
    console.print("[dim]Options for one command:[/] hf-stats help find")
    console.print("[dim]Works with models, datasets, Spaces and pasted links. "
                  "Add --json to any command for scripts.[/]")


def found(console: Console, f: Found) -> None:
    console.print()
    if not f.repos:
        console.print("Nothing found. Try fewer words or filters.")
    else:
        roomy = console.width >= 100
        table = Table(box=None)
        table.add_column(f"{f.type.capitalize()}s", overflow="fold")
        if f.type == "model":
            table.add_column("Params", justify="right", no_wrap=True)
        if f.type != "space":
            table.add_column("30 days", justify="right", no_wrap=True)
        table.add_column("Likes", justify="right", no_wrap=True)
        if roomy and f.type != "space":
            table.add_column("Task", overflow="fold")
            table.add_column("License", overflow="fold")
        for r in f.repos:
            cells = [safe(r.id) + (" [yellow]gated[/]" if r.gated else "")]
            if f.type == "model":
                cells.append(_maybe(r.parameters, compact))
            if f.type != "space":
                cells.append(_maybe(r.downloads_30d, compact))
            cells.append(_maybe(r.likes, compact))
            if roomy and f.type != "space":
                cells += [_maybe(r.task), _maybe(r.license)]
            table.add_row(*cells)
        console.print(table)
    console.print()
    _notes(console, f.notes)


_NO_GPU = ("No NVIDIA GPU was counted. If the computer has a GPU, add its memory, "
           "such as --vram 8.")


def _computer(ram: int | None, vram: int | None) -> str:
    memory = [f"{amount / 2**30:.0f} GB {name}" for amount, name in
              ((ram, "memory"), (vram, "GPU memory")) if amount]
    return f"For a computer with {' and '.join(memory) or 'unknown memory'}"


_KINDS = {"chat": ("Chat", "Talk, write, code, and read images"),
          "image": ("Image", "Make or edit pictures"),
          "video": ("Video", "Make video from text or a picture"),
          "transcribe": ("Speech to text", "Turn recordings into text"),
          "speak": ("Text to speech", "Read text aloud"),
          "music": ("Music and sound", "Make music and sound effects")}


def kinds(console: Console, ram: int | None, vram: int | None) -> None:
    console.print()
    console.print("[bold]What do you want to run?[/]")
    console.print(f"[dim]{_computer(ram, vram)}[/]\n")
    for name, (title, what) in _KINDS.items():
        console.print(f"  [cyan]hf-stats fits {name}[/]\n      {title}: [dim]{what}[/]")
    console.print()
    if not vram:
        _notes(console, [_NO_GPU])


def runnable(console: Console, r: Runnable) -> None:
    facts = [f"{amount / 2**30:.0f} GB {name}" for amount, name in
             ((r.vram, "GPU"), (r.ram, "RAM")) if amount]
    if not r.vram:
        facts.append("no GPU found")
    if r.context:
        facts.append(f"{_tokens(r.context)} context")
    console.print()
    console.print(f"[bold]{_KINDS[r.kind][0]} models for this computer[/]")
    console.print(f"[dim]{' · '.join(facts)}[/]\n")
    if r.models:
        console.print(_runnable_table(console, r))
    fitting = r.counts["yes"] + r.counts["maybe"]
    if not fitting:
        console.print("None of the popular ones look like they'd run here.")
    console.print()
    listed = [m.runs for m in r.models]
    left = fitting - listed.count("yes") - listed.count("maybe")
    hints = [(r.kind == "chat" and fitting, "get the right file, and how to run it",
              "hf-stats pick <model>"),
             (left, f"up to {left} more that fit", f"--{min(left + len(r.models), 20)}"),
             (r.more_with_offload, f"{r.more_with_offload} more by splitting across GPU and "
                                   "RAM (slower)", "--offload"),
             (r.counts["no"] + r.counts["unknown"] - listed.count("no") - listed.count("unknown"),
              f"everything checked, with {r.counts['no']} too big and "
              f"{r.counts['unknown']} unknown", "--all"),
             (r.kind == "chat", "for longer chats and documents", "--context 32k"),
             (not r.vram, "if there is a GPU we couldn't see", "--vram 8")]
    grid = Table.grid(padding=(0, 2))
    for show, text, option in hints:
        if show:
            grid.add_row(f"[cyan]{option}[/]", f"[dim]{text}[/]")
    console.print(grid)
    console.print()
    _notes(console, [*r.notes, *_legend(r)])


def _tokens(count: int) -> str:
    return f"{count // 1024}K" if count % 1024 == 0 else f"{count:,}"


def _legend(r: Runnable) -> list[str]:
    """Explains only the marks that appear."""
    notes = []
    if any(m.tokens_per_second for m in r.models):
        notes.append("Tok/s, tokens per second, is a rough guess. A token is about ¾ of a word.")
    if r.kind == "chat" and any(m.tokens_per_second is None and m.where for m in r.models):
        notes.append("– means the speed can't be guessed for that model or GPU.")
    if any(_more(r, m) for m in r.models):
        notes.append("+ needs more than shown, as its conversation memory couldn't be read.")
    if any(m.at_most for m in r.models):
        notes.append("≤ needs this or less.")
    gated = [m.id for m in r.models if m.gated]
    if gated:
        notes.append(f"Needs sign-up on Hugging Face: {', '.join(gated)}.")
    return notes


def _more(r: Runnable, m: RunnableModel) -> bool:
    return r.kind == "chat" and m.where is not None and m.context_memory is None


def _runnable_table(console: Console, r: Runnable) -> Table:
    chat, gpu = r.kind == "chat", bool(r.vram)
    plain = console.no_color or console.color_system is None
    # Everything but the names has a known width, so names get the rest.
    bar = 16 if console.width >= 100 else 10 if chat and gpu else 13
    columns = [("#", "right", 2 if len(r.models) < 100 else 3), ("Model", "left", 0),
               ("Split" if gpu and r.offload else "Memory used" if gpu else "RAM used",
                "left", bar)]
    columns += [("GPU", "right", 8), ("RAM", "right", 8)] if gpu else [("Needs", "right", 8)]
    columns += [("Tok/s", "right", 5)] if chat else []
    room = console.width - sum(width for *_, width in columns) - 3 * len(columns) - 1
    longest = max(len(m.id) for m in r.models)
    table = Table(box=box.ROUNDED, border_style="bright_black", header_style="dim")
    for name, justify, width in columns:
        table.add_column(name, justify=justify, overflow="fold",
                         width=width or max(12, min(room, longest)))
    for rank, m in enumerate(r.models, 1):
        name = safe(m.id) if len(m.id) <= room else safe(m.id).replace("/", "/\n", 1)
        cells = [f"[dim]{rank}[/]", name, _memory_bar(r, m, bar, plain)]
        need = "" if m.memory_estimate is None else (
            f"{'≤' if m.at_most else ''}{_memory(m.memory_estimate)}")
        if m.where == "split":
            mark = "+" if _more(r, m) else ""
            cells += [_memory(m.gpu_memory),
                      f"{'≤' if m.at_most else ''}{_memory(m.ram_memory)}{mark}"]
        elif m.where:
            need += "+" if _more(r, m) else ""
            cells += [need, DASH] if m.where == "gpu" else [DASH, need] if gpu else [need]
        else:  # nowhere to put it, so say what it would take
            cells += [DASH] * gpu + [f"[dim]{need}[/]" if need else DASH]
        if chat:
            cells.append(_speed(m.tokens_per_second))
        table.add_row(*cells)
    return table


def _memory(amount: int) -> str:
    """In the units computers are sold in, so an 8 GB GPU never seems to hold more than 8."""
    gb = amount / 2**30
    return f"{gb:.0f} GB" if gb >= 100 else f"{gb:.1f} GB"


def _speed(guess: tuple[float, float] | None) -> str:
    if guess is None:
        return DASH
    slow, fast = (max(1, round(v)) for v in guess)
    return f"~{slow}" if slow == fast else f"{slow}-{fast}"


def _memory_bar(r: Runnable, m: RunnableModel, width: int, plain: bool) -> str:
    """How full the memory it runs in would be. With offloading, both kinds share one scale."""
    if m.where is None or not m.memory_estimate:
        return {"maybe": "[yellow]if smaller[/]" if m.why == "if compressed" else
                "[yellow]very tight[/]", "no": "[red]too big[/]"}.get(m.runs, "[dim]unknown[/]")
    both = (r.vram or 0) + (r.ram or 0)
    total = both if r.offload and r.vram else r.vram if m.where == "gpu" else r.ram
    used = max(1, min(width, round(m.memory_estimate / (total or both) * width)))
    gpu = 0
    if m.where == "split":
        used = max(2, used)
        gpu = max(1, min(used - 1, round((m.gpu_memory or 0) / both * width)))
    elif m.where == "gpu":
        gpu = used
    color = "yellow" if m.where == "split" else "cyan"
    rest = " " if plain else "▄"  # without colour, a drawn track would look like a full bar
    return (f"[green]{'▄' * gpu}[/][{color}]{'▄' * (used - gpu)}[/]"
            f"[bright_black dim]{rest * (width - used)}[/]")


_FITS = {"gpu": "[green]on your GPU[/]", "split": "[yellow]split, slower[/]",
         "ram": "[green]yes[/]", "no": "[red]too big[/]"}


def picked(console: Console, p: Pick) -> None:
    console.print()
    console.print(f"[bold]{safe(p.id)}[/]")
    console.print(f"[dim]{_computer(p.ram, p.vram)}[/]")
    console.print()
    best = next((i for i, v in enumerate(p.variants) if v.recommended), None)
    # Long lists: keep the neighbours of the pick, which are the realistic alternatives.
    start = 0 if best is None else max(0, min(best - 5, len(p.variants) - 12))
    shown = p.variants[start:start + 12]
    names = [v.name for v in p.variants]
    table = Table(box=None)
    table.add_column("")
    table.add_column("Version", overflow="fold")
    table.add_column("Download", justify="right", no_wrap=True)
    table.add_column("Needs about", justify="right", no_wrap=True)
    table.add_column("Fits", no_wrap=True)
    for v in shown:
        style = "bold" if v.recommended else None
        label = v.name if v.name and names.count(v.name) == 1 else v.files[0]
        table.add_row("[green]>[/]" if v.recommended else "", safe(label),
                      size(v.size), _maybe(v.memory_estimate, _memory),
                      _FITS.get(v.fits or "", DASH), style=style)
    console.print(table)
    if len(shown) < len(p.variants):
        console.print(f"[dim]{len(p.variants) - len(shown)} more versions with --json.[/]")
    if p.commands:
        console.print()
        for name, command in p.commands.items():
            console.print(f"[dim]{name}[/]")
            console.print(f"  [cyan]{safe(command)}[/]", soft_wrap=True)
    console.print()
    notes = list(p.notes)
    if not p.vram:
        notes.append(_NO_GPU)
    _notes(console, notes)


_CHANGES = {"downloads_30d": "30-day downloads", "downloads_all_time": "downloads",
            "likes": "likes", "commits": "commits", "discussions": "discussions",
            "derived_models": "models built on it"}


def watched(console: Console, w: WatchReport) -> None:
    console.print()
    for r in w.repos:
        since = f" [dim]since {r.since:%Y-%m-%d}[/]" if r.since else ""
        console.print(f"[bold]{safe(r.id)}[/] [dim]{r.type}[/]{since}")
        if r.error:
            console.print(f"  [red]{safe(r.error)}[/]")
        elif r.since is None and r.now:
            now = [f"{compact(v)} {label}" for key, label in _CHANGES.items()
                   if (v := getattr(r.now, key)) is not None and key in (
                       "downloads_30d", "likes", "commits")]
            console.print(f"  Added. [dim]Now: {', '.join(now)}[/]")
        elif not r.changes and not r.new_commits:
            console.print("  [dim]No changes[/]")
        for c in r.changes:
            delta = c.after - c.before
            text = f"{delta:+,}" if abs(delta) < 10000 else ("+" if delta > 0 else "-") + compact(
                abs(delta))
            console.print(f"  [{'green' if delta > 0 else 'red'}]{text}[/] "
                          f"{_CHANGES.get(c.what, c.what)} [dim](now {compact(c.after)})[/]")
        for commit in r.new_commits[:3]:
            console.print(f"  [dim]{commit.date:%Y-%m-%d}[/] {safe(commit.title)}")
        console.print()
    _notes(console, w.notes)
