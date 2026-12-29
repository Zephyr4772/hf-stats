"""Commands. All data comes from core; this module only parses options and picks a view."""

import json
import sys
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel
from rich.console import Console
from typer.core import TyperGroup

from hf_stats_core import HFStats, HFStatsError, RateLimited, __version__
from hf_stats_core.cache import Cache

from . import views


class _DefaultToShow(TyperGroup):
    """Lets `hf-stats owner/repo` mean `hf-stats show owner/repo`."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        own = {"--help", "-h", "--version", "--install-completion", "--show-completion"}
        if args and args[0] not in self.commands and args[0].split("=")[0] not in own:
            first, *rest = args
            if first.startswith("-") or "/" in first or not rest or rest[0].startswith("-"):
                args = ["show", *args]
        return super().parse_args(ctx, args)


app = typer.Typer(cls=_DefaultToShow, no_args_is_help=True, pretty_exceptions_enable=False,
                  context_settings={"help_option_names": ["-h", "--help"]},
                  help="Detailed stats for any Hugging Face model, dataset or Space. "
                       "Try: hf-stats Qwen/Qwen2.5-0.5B-Instruct")


class RepoType(str, Enum):
    model = "model"
    dataset = "dataset"
    space = "space"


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
    no_third_party: Annotated[bool, typer.Option(
        "--no-third-party", help="Only contact huggingface.co. Slower the first time.")] = False,
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Downloads and likes over time, from the Model Pulse open dataset."""
    _run(lambda s: s.history(repo, _type(repo_type), None if everything else days,
                             not no_third_party),
         lambda c, r: views.history(c, r, metric.value if metric else None), as_json, no_cache)


@app.command()
def compare(
    repos: Annotated[list[str], typer.Argument(help="2 to 5 repos.", show_default=False)],
    repo_type: Type = None, as_json: Json = False, no_cache: NoCache = False,
) -> None:
    """Up to five repos side by side."""
    _run(lambda s: s.compare(repos, _type(repo_type)), views.comparison, as_json, no_cache)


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
    app()


if __name__ == "__main__":
    run()
