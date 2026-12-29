"""Commands. All data comes from core; this module only parses options and picks a view."""

import errno
import json
import os
import re
import sys
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel
from rich.console import Console
from typer.core import TyperGroup

from hf_stats_core import HFStats, HFStatsError, RateLimited, __version__, hardware
from hf_stats_core.cache import Cache
from hf_stats_core.context import CONTEXT

from . import views


class _DefaultToShow(TyperGroup):
    """Lets `hf-stats owner/repo` mean `hf-stats show owner/repo`."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if args and args[0] in ("fits", "find"):  # --20 is short for --limit 20
            args = [f"--limit={a[2:]}" if re.fullmatch(r"--\d+", a) else a for a in args]
        own = {"--help", "-h", "--version", "--install-completion", "--show-completion"}
        if args and args[0] not in self.commands and args[0].split("=")[0] not in own:
            first, *rest = args
            if first.startswith("-") or "/" in first or not rest or rest[0].startswith("-"):
                args = ["show", *args]
        return super().parse_args(ctx, args)


app = typer.Typer(cls=_DefaultToShow, no_args_is_help=True, pretty_exceptions_enable=False,
                  context_settings={"help_option_names": ["-h", "--help"]},
                  help="Find, pick and follow Hugging Face models, datasets and Spaces. "
                       "Run 'hf-stats help' for examples.")


class RepoType(str, Enum):
    model = "model"
    dataset = "dataset"
    space = "space"


class Kind(str, Enum):
    chat = "chat"
    image = "image"
    video = "video"
    transcribe = "transcribe"
    speak = "speak"
    music = "music"


class Sort(str, Enum):
    trending = "trending"
    downloads = "downloads"
    likes = "likes"
    new = "new"


class BadgeMetric(str, Enum):
    downloads = "downloads"
    downloads_all = "downloads-all"
    likes = "likes"
    params = "params"
    size = "size"


class HistoryMetric(str, Enum):
    downloads = "downloads"
    monthly = "monthly"
    total = "total"
    likes = "likes"


Repo = Annotated[str, typer.Argument(help="owner/repo, datasets/owner/repo or a link.",
                                     show_default=False)]
Type = Annotated[RepoType | None, typer.Option("--type", "-t", show_default=False,
                 help="Which kind of repo, if several share the id.")]
Json = Annotated[bool, typer.Option("--json", help="Print JSON instead.")]
RamOption = Annotated[float | None, typer.Option("--ram", min=0.5, help="Memory in GB.",
                                                 show_default="this computer's")]
VramOption = Annotated[float | None, typer.Option("--vram", min=0, help="GPU memory in GB.",
                                                  show_default="this computer's")]
Offload = Annotated[bool, typer.Option(
    "--offload", help="Also count models split between the GPU and normal memory. Slower.")]
Context = Annotated[str | None, typer.Option(
    "--context", "-c", show_default="8k",
    help="Chat only: how long a conversation to leave room for, in tokens, like 32k.")]
ThirdParty = Annotated[bool, typer.Option(
    "--no-third-party", help="Only contact huggingface.co for history. Slower the first time.")]
NoCache = Annotated[bool, typer.Option("--no-cache", help="Fetch everything fresh.")]


def _run(work: Callable[[HFStats], BaseModel], view: Callable[[Console, Any], None],
         as_json: bool, no_cache: bool) -> None:
    cache = Cache(enabled=not no_cache)
    cache.prune()
    errors = Console(stderr=True)
    try:
        with HFStats(use_local_token=True, cache=cache) as stats:
            if as_json or not errors.is_terminal:
                result = work(stats)
            else:
                with errors.status("Asking the Hub..."):
                    result = work(stats)
    except HFStatsError as e:
        if as_json:
            error: dict[str, Any] = {"code": e.code, "message": str(e)}
            if isinstance(e, RateLimited):
                error["retry_after"] = e.retry_after
            print(json.dumps({"error": error}), file=sys.stderr)
        else:
            errors.print(f"[bold red]Error:[/] {views.safe(str(e))}")
        raise typer.Exit(1) from e
    if as_json:
        print(result.model_dump_json(indent=2))
    else:
        view(Console(highlight=False), result)


def _type(repo_type: RepoType | None) -> str | None:
    return repo_type.value if repo_type else None


def _version(value: bool) -> None:
    if value:
        print(f"hf-stats {__version__}")
        raise typer.Exit()


@app.callback()
def _main(version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True,
                                                help="Show the version.")] = False) -> None:
    pass


def _memory(ram: float | None, vram: float | None) -> tuple[int | None, int | None]:
    """What the user typed, in GB, or else what this computer has."""
    if ram is not None:
        # They are describing some computer, maybe not this one, so don't mix in our own GPU.
        return round(ram * hardware.GIB), None if vram is None else round(vram * hardware.GIB)
    total = hardware.ram()
    if vram is not None:
        return total, round(vram * hardware.GIB)
    if total and hardware.shares_memory():
        return total, total * 2 // 3  # roughly what macOS lets the GPU use
    return total, hardware.vram()


def _gpu_name(ram: float | None, vram: float | None) -> str | None:
    """Which GPU sets the speed. A typed size means some other computer, so we can't know."""
    if ram is not None or vram is not None:
        return None
    if hardware.shares_memory():
        return hardware.apple_chip()
    found = hardware.gpu()
    return found[0] if found else None


def _tokens(text: str) -> int:
    """32k means 32 x 1024, the way models count."""
    found = re.fullmatch(r"(\d{1,7})(k?)", text.strip().lower())
    count = int(found.group(1)) * (1024 if found.group(2) else 1) if found else 0
    if not 512 <= count <= 2**21:
        raise typer.BadParameter("use a number of tokens from 512 to 2048k, such as 8192 or 32k.",
                                 param_hint="--context")
    return count


def _shared(vram: float | None) -> bool:
    """One pool of memory can't be split in two. A typed GPU size means another computer."""
    return vram is None and hardware.shares_memory()


@app.command("help")
def help_(ctx: typer.Context, command: Annotated[str | None, typer.Argument(
        help="Show the options of one command.", show_default=False)] = None) -> None:
    """Every command, with an example of each."""
    group = ctx.parent.command
    if command is None:
        views.guide(Console(highlight=False))
    elif command in group.commands:
        chosen = group.commands[command]
        with typer.Context(chosen, info_name=command, parent=ctx.parent) as inner:
            print(chosen.get_help(inner))
    else:
        Console(stderr=True).print(f"[bold red]Error:[/] There is no '{views.safe(command)}' "
                                   "command. Run 'hf-stats help' to see them all.")
        raise typer.Exit(2)


@app.command()
def find(
    words: Annotated[list[str] | None, typer.Argument(
        help="Words in the name. For Spaces, describe what you want.",
        show_default=False)] = None,
    task: Annotated[str | None, typer.Option(
        help="Such as text-generation or text-to-speech.", show_default=False)] = None,
    max_params: Annotated[str | None, typer.Option(help="Such as 7B.", show_default=False)] = None,
    min_params: Annotated[str | None, typer.Option(help="Such as 500M.",
                                                   show_default=False)] = None,
    license: Annotated[str | None, typer.Option(help="Such as mit or apache-2.0.",
                                                show_default=False)] = None,
    gguf: Annotated[bool, typer.Option("--gguf", help="Only repos with GGUF files.")] = False,
    sort: Annotated[Sort | None, typer.Option("--sort", "-s", show_default=False,
                    help="Trending, or downloads when you search for a name.")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=50)] = 15,
    repo_type: Annotated[RepoType, typer.Option("--type", "-t")] = RepoType.model,
    as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Search for models, datasets or Spaces."""
    query = " ".join(words) if words else None
    order = sort.value if sort else "downloads" if query and repo_type != "space" else "trending"

    def work(stats: HFStats) -> BaseModel:
        return stats.find(query, repo_type=repo_type.value, sort=order, task=task,
                          license=license, min_params=min_params, max_params=max_params,
                          gguf=gguf, limit=limit)

    _run(work, views.found, as_json, no_cache)


@app.command("fits")
def fits_(
    kind: Annotated[Kind | None, typer.Argument(
        help="What you want to do. Leave out to see the choices.", show_default=False)] = None,
    everything: Annotated[bool, typer.Option(
        "--all", help="List everything checked, even too big or unknown.")] = False,
    offload: Offload = False,
    limit: Annotated[int | None, typer.Option(
        "--limit", "-n", min=1, show_default="5",
        help="How many to list. Or just the number, like --20.")] = None,
    context: Context = None,
    ram: RamOption = None, vram: VramOption = None,
    as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Popular models your computer can run: chat, image, video and more."""
    tokens = _tokens(context) if context else CONTEXT
    if context and kind not in (None, Kind.chat):
        raise typer.BadParameter("only chat models hold a conversation.", param_hint="--context")
    memory = _memory(ram, vram)
    if kind is None:
        if as_json:
            print(json.dumps({"kinds": [k.value for k in Kind], "ram": memory[0],
                              "vram": memory[1]}))
        else:
            views.kinds(Console(highlight=False), *memory)
        return
    count = limit or (None if everything else 5)
    _run(lambda s: s.runnable(kind.value, *memory, offload=offload and not _shared(vram),
                              limit=count, everything=everything, context=tokens,
                              gpu=_gpu_name(ram, vram)),
         views.runnable, as_json, no_cache)


@app.command()
def pick(
    repo: Repo,
    ram: RamOption = None, vram: VramOption = None, offload: Offload = False,
    context: Context = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Which file of a model to download for your computer, and how to run it."""
    tokens = _tokens(context) if context else CONTEXT
    _run(lambda s: s.pick(repo, *_memory(ram, vram), offload and not _shared(vram), tokens),
         views.picked, as_json, no_cache)


@app.command()
def watch(
    repos: Annotated[list[str] | None, typer.Argument(
        help="Repos to add. Leave out to see what changed.", show_default=False)] = None,
    remove: Annotated[bool, typer.Option("--remove", help="Stop watching these repos.")] = False,
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Follow repos and see what changed since you last looked. Stored on this computer."""
    def work(stats: HFStats) -> BaseModel:
        if remove:
            if not repos:
                raise HFStatsError("Say which repos to remove.")
            return stats.unwatch(repos, _type(repo_type))
        return stats.watch(repos, _type(repo_type))

    _run(work, views.watched, as_json, no_cache)


@app.command()
def show(repo: Repo, repo_type: Type = None, as_json: Json = False,
         no_cache: NoCache = False) -> None:
    """Everything about one repo. This is the default command."""
    _run(lambda s: s.show(repo, _type(repo_type)), views.overview, as_json, no_cache)


@app.command()
def history(
    repo: Repo,
    days: Annotated[int, typer.Option("--days", "-d", min=1, help="How far back to go.")] = 90,
    everything: Annotated[bool, typer.Option("--all", help="All history, from July 2024.")] = False,
    metric: Annotated[HistoryMetric | None, typer.Option(
        "--metric", "-m", show_default=False,
        help="Chart downloads per day, monthly (rolling 30 days), total or likes.")] = None,
    no_third_party: ThirdParty = False,
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Downloads and likes over time, from the Model Pulse open dataset."""
    _run(lambda s: s.history(repo, _type(repo_type), None if everything else days,
                             not no_third_party),
         lambda c, r: views.history(c, r, metric.value if metric else None), as_json, no_cache)


@app.command()
def compare(
    repos: Annotated[list[str], typer.Argument(help="2 to 5 repos.", show_default=False)],
    days: Annotated[int | None, typer.Option(
        "--days", "-d", min=1, show_default=False,
        help="Also compare downloads over this many days.")] = None,
    no_third_party: ThirdParty = False,
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Up to five repos side by side."""
    _run(lambda s: s.compare(repos, _type(repo_type), days, not no_third_party),
         views.comparison, as_json, no_cache)


@app.command()
def tree(
    repo: Repo,
    top: Annotated[int, typer.Option("--top", min=1, max=10, help="Repos per group.")] = 5,
    depth: Annotated[int, typer.Option("--depth", min=1, max=3, help="Generations down.")] = 1,
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """What a repo was built from, and what was built on it."""
    _run(lambda s: s.tree(repo, _type(repo_type), top, depth), views.tree, as_json, no_cache)


@app.command()
def me(
    username: Annotated[str | None, typer.Argument(
        help="A user or organization. Leave out to use your own token.",
        show_default=False)] = None,
    as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Totals across everything a user or organization has published."""
    _run(lambda s: s.profile(username), views.profile, as_json, no_cache)


@app.command()
def badge(
    repo: Repo,
    metric: Annotated[BadgeMetric, typer.Option("--metric", "-m",
                                                help="Which number.")] = BadgeMetric.downloads,
    label: Annotated[str | None, typer.Option(help="Text on the left side.",
                                              show_default=False)] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", dir_okay=False,
                      help="Save the SVG here instead of printing it.", show_default=False)] = None,
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """An SVG badge with today's number. It does not update itself."""
    def view(console: Console, result: Any) -> None:
        if output is None:
            sys.stdout.write(result.svg)
        else:
            console.print(f"Saved {views.safe(str(output))} "
                          f"({views.safe(result.label)}: {views.safe(result.value)})")

    def work(stats: HFStats) -> BaseModel:
        result = stats.badge(repo, _type(repo_type), metric.value, label)
        if output is not None:
            try:
                output.write_text(result.svg, encoding="utf-8")
            except OSError as e:
                raise HFStatsError(f"Could not write {output}: {e.strerror}.") from e
        return result

    _run(work, view, as_json, no_cache)


def run() -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows pipes default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        app()
    except OSError as e:
        # Output piped into something that stopped reading, like `| head`. Windows says EINVAL.
        if e.errno not in (errno.EPIPE, errno.EINVAL) or sys.stdout.isatty():
            raise
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)


if __name__ == "__main__":
    run()
