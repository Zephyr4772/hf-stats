import json

import httpx
import pytest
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


def test_every_command_speaks_json(run, hub):
    hub.routes["modelpulse.ifsp.dev/api/model/acme/tiny"] = {
        "series": {"day": ["2025-03-01", "2025-03-02"], "dl30": [1, 2], "dl_all": [1, 3],
                   "likes": [0, 1]}}
    hub.routes["/api/users/acme/overview"] = {"user": "acme"}
    for args in (["show", "acme/tiny"], ["history", "acme/tiny"], ["tree", "acme/tiny"],
                 ["compare", "acme/tiny", "acme/data"], ["me", "acme"], ["badge", "acme/tiny"]):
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
