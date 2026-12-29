import json
import subprocess
import sys

import httpx
import pytest
from rich.text import Text
from typer.testing import CliRunner

import hf_stats_cli.main as cli
from hf_stats_core import HFStats

runner = CliRunner()


@pytest.fixture
def run(hub, monkeypatch):
    monkeypatch.setattr(cli, "HFStats", lambda **kw: HFStats(
        transport=httpx.MockTransport(hub), **kw))
    monkeypatch.setenv("COLUMNS", "120")
    return lambda *args: runner.invoke(cli.app, list(args))


@pytest.mark.parametrize("args", [["acme/tiny"], ["show", "acme/tiny"], ["--json", "acme/tiny"],
                                  ["https://huggingface.co/acme/tiny", "--json"]])
def test_show_is_the_default(run, args):
    result = run(*args)
    assert result.exit_code == 0, result.output
    assert "acme/tiny" in result.stdout
    if "--json" in args:
        assert json.loads(result.stdout)["downloads_30d"] == 1234


def test_bare_names_and_typos(run, hub):
    hub.routes["/api/models/gpt2"] = dict(hub.routes["/api/models/acme/tiny"], id="gpt2")
    assert run("gpt2", "--type", "model").exit_code == 0
    assert run("gpt2").exit_code == 0
    typo = run("histroy", "acme/tiny")
    assert typo.exit_code == 2 and "No such command" in typo.stderr


def test_help_and_version(run):
    assert "history" in run("--help").stdout
    assert run("--version").stdout.startswith("hf-stats ")


def test_watch_can_stop(run):
    assert "Added" in run("watch", "acme/tiny").stdout
    assert "0 left" in run("watch", "acme/tiny", "--remove").stdout
    assert run("watch", "--remove").exit_code == 1


def test_watch_shows_what_changed(run, tmp_path):
    run("watch", "acme/tiny")
    path = tmp_path / "watchlist.json"
    body = json.loads(path.read_text())
    body["repos"]["model:acme/tiny"][0] |= {
        "at": "2025-01-15T00:00:00Z", "likes": 9, "downloads_all_time": 1000, "commits": 0}
    path.write_text(json.dumps(body))
    out = run("watch").stdout
    for text in ("since 2025-01-15", "-2 likes (now 7)", "+55.8K downloads", "+1 commits",
                 "2025-02-01 [bold]hi"):
        assert text in out, out


def test_closed_pipe_is_quiet():
    # Enough output to outgrow the pipe while nobody reads it.
    code = ("import hf_stats_cli.main as m; m.app = lambda: [print('x' * 1000) "
            "for _ in range(5000)]; m.run()")
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as process:
        process.stdout.read(10)
        process.stdout.close()
        assert process.stderr.read() == b""
        assert process.wait(20) == 1


def test_help_lists_every_command(run):
    listing = run("help").stdout
    for name in {
            c.name or c.callback.__name__ for c in cli.app.registered_commands} - {"help", "show"}:
        assert f"hf-stats {name}" in listing, name
    # GitHub makes Typer colour its output, which puts codes inside the option names.
    assert "--sort" in Text.from_ansi(run("help", "find").stdout).plain
    assert run("help", "nope").exit_code == 2


def test_every_command_speaks_json(run, hub):
    hub.routes["modelpulse.ifsp.dev/api/model/acme/tiny"] = {
        "series": {"day": ["2025-03-01", "2025-03-02"], "dl30": [1, 2], "dl_all": [1, 3],
                   "likes": [0, 1]}}
    hub.routes["/api/users/acme/overview"] = {"user": "acme"}
    hub.routes["/api/models/acme/gg"] = dict(hub.routes["/api/models/acme/tiny"], id="acme/gg")
    hub.routes["/api/models/acme/gg/tree/main"] = [
        {"type": "file", "path": "gg-Q4_K_M.gguf", "size": 10**9}]
    for args in (["show", "acme/tiny"], ["history", "acme/tiny"], ["tree", "acme/tiny"],
                 ["compare", "acme/tiny", "acme/data"], ["find", "tiny"],
                 ["fits"], ["fits", "chat"],
                 ["compare", "acme/tiny", "acme/data", "--days", "30"],
                 ["pick", "acme/gg", "--ram", "16"], ["watch", "acme/tiny"], ["watch"],
                 ["me", "acme"], ["badge", "acme/tiny"]):
        result = run(*args, "--json")
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)
        plain = run(*args)
        assert plain.exit_code == 0 and plain.stdout


def test_errors(run):
    result = run("acme/nope", "--json")
    assert result.exit_code == 1 and result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "not_found_or_private"
    assert "Error:" in run("acme/nope").stderr
    assert run("me").exit_code == 1


def test_space_shows_missing_downloads(run):
    out = run("acme/demo").stdout
    assert "does not publish downloads" in out and "30-day downloads" not in out


def test_repo_text_cannot_control_the_terminal(run):
    out = run("acme/tiny").stdout
    assert "[bold]hi" in out and "\x1b[31m" not in out


@pytest.mark.parametrize("width", ["40", "60", "80", "100", "200"])
def test_commit_dates_are_never_cut(run, hub, monkeypatch, width):
    monkeypatch.setenv("COLUMNS", width)
    hub.routes["/api/models/acme/tiny/commits/main"] = [
        {"id": "c", "title": "long title " * 20, "date": "2025-02-01T00:00:00.000Z",
         "authors": [{"user": "someone-with-a-long-name"}, {"user": "another-long-name"}]}]
    out = run("acme/tiny").stdout
    assert "2025-02-01  long" in out[out.index("Latest commits"):]


def test_badge_to_file(run, tmp_path):
    target = tmp_path / "b.svg"
    assert run("badge", "acme/tiny", "-m", "likes", "-o", str(target)).exit_code == 0
    assert target.read_text().startswith("<svg")
    assert run("badge", "acme/tiny", "-o", str(tmp_path / "no" / "b.svg")).exit_code == 1


def test_fits_number_and_offload(run, hub):
    hub.routes["/api/models"] = [
        {"id": f"a/m{i}", "downloads": i, "safetensors": {"total": 10**9}} for i in range(12)] + [
        {"id": "a/big", "downloads": 1, "safetensors": {"total": 25 * 10**9}}]
    pc = ("--ram", "16", "--vram", "8")

    def listed(*args):
        result = run("fits", "chat", *pc, "--json", *args)
        assert result.exit_code == 0, result.output
        body = json.loads(result.stdout)
        return len(body["models"]), body["counts"]["yes"], body["more_with_offload"]

    assert listed() == (5, 12, 1)
    assert listed("--10") == listed("--limit", "10") == (10, 12, 1)
    assert listed("--all")[0] == 13 and listed("--all", "--7")[0] == 7
    assert listed("--offload") == (5, 13, 0)
    plain = run("fits", "chat", *pc).stdout
    assert "7 more" in plain and "--offload" in plain and "Memory used" in plain
    assert "hf-stats pick <model>" in plain
    assert "▄ " in plain  # the bar isn't full, and says so without colour
    split = run("fits", "chat", *pc, "--offload", "--20").stdout
    assert "Split" in split and "GPU + RAM" not in split
    assert "7.6 GB" in split  # the most an 8 GB GPU may hold
    assert "--offload" not in run("fits", "chat", "--ram", "16").stdout  # no GPU to split with
    assert run("fits", "chat", "--0").exit_code == 2
    assert "32K context" in run("fits", "chat", *pc, "--context", "32k").stdout
    for bad in (("chat", "--context", "lots"), ("chat", "--context", "3"),
                ("image", "--context", "32k")):
        assert run("fits", *bad).exit_code == 2
    assert run("find", "x", "--3").exit_code == 0
    assert hub.requests[-1].url.params["limit"] == "3"
