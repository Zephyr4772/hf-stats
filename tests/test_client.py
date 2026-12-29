import httpx
import pytest

from hf_stats_core import Gated, HFStatsError, NotFound, RateLimited, Unavailable
from hf_stats_core.cache import Cache
from hf_stats_core.client import find_token


def test_never_fetches_files_that_count_as_downloads(stats, hub):
    with pytest.raises(HFStatsError, match="count as a download"):
        stats.client.request("https://huggingface.co/acme/tiny/resolve/main/config.json")
    for repo in ("acme/tiny", "datasets/acme/data", "spaces/acme/demo"):
        stats.show(repo)
    assert not [p for p in hub.paths() if "/resolve" in p or "/raw/" in p]


def test_token_only_goes_to_hugging_face(make, hub):
    client = make(token="hf_secret").client
    hub.routes |= {"/x": {}, "/away": httpx.Response(
        302, headers={"Location": "https://elsewhere.example/x"})}
    for url in ("https://huggingface.co/x", "https://modelpulse.ifsp.dev/x",
                "http://huggingface.co/x", "https://huggingface.co/away"):
        client.request(url)
    sent = [(str(r.url), "authorization" in r.headers) for r in hub.requests]
    assert sent == [("https://huggingface.co/x", True), ("https://modelpulse.ifsp.dev/x", False),
                    ("http://huggingface.co/x", False), ("https://huggingface.co/away", True),
                    ("https://elsewhere.example/x", False)]


def test_cache_is_reused_but_never_shared_between_tokens(make, hub):
    hub.routes["/x"] = {"n": 1}
    make(token="a", cache=True).client.json("/x")
    make(token="a", cache=True).client.json("/x")
    assert len(hub.requests) == 1
    make(cache=True).client.json("/x")
    make(token="b", cache=True).client.json("/x")
    assert len(hub.requests) == 3


def test_token_is_never_written_to_disk(make, hub, tmp_path):
    hub.routes["/x"] = {"n": 1}
    make(token="hf_secret", cache=True).client.json("/x")
    files = list((tmp_path / "cache").iterdir())
    assert files and all("hf_secret" not in f.read_text() + f.name for f in files)


def test_broken_cache_is_ignored(tmp_path):
    cache = Cache(tmp_path)
    cache.set("k", 1)
    next(tmp_path.glob("*.json")).write_text("{nope")
    assert cache.get("k", 60) is None
    blocked = tmp_path / "file"
    blocked.write_text("")
    Cache(blocked).set("k", 1)
    assert Cache(tmp_path).get("missing", 60) is None


def test_expiry(tmp_path):
    cache = Cache(tmp_path)
    cache.set("k", 1)
    assert cache.get("k", 60) == 1
    assert cache.get("k", 0) is None


def test_errors(stats, hub):
    hub.routes |= {"/gated": (401, {}, {"X-Error-Code": "GatedRepo"}), "/gone": (404, {}, {}),
                   "/down": (503, {}, {}), "/dead": httpx.ConnectError("no"),
                   "/html": httpx.Response(200, text="<html>")}
    for path, error in (("/gated", Gated), ("/gone", NotFound), ("/private", NotFound),
                        ("/down", Unavailable), ("/dead", Unavailable), ("/html", Unavailable)):
        with pytest.raises(error):
            stats.client.json(path)
    assert hub.paths().count("/down") == 3
    hub.routes["/empty"] = httpx.Response(200)
    with pytest.raises(Unavailable, match="empty answer"):
        stats.client.json("/empty")


def test_rate_limit(stats, hub):
    hub.routes["/slow"] = (429, {}, {"RateLimit": '"api";r=0;t=200'})
    with pytest.raises(RateLimited) as e:
        stats.client.json("/slow")
    assert e.value.retry_after == 200 and "HF_TOKEN" in str(e.value)
    assert len(hub.requests) == 1

    answers = iter([(429, {}, {"RateLimit": '"api";r=0;t=2'}), {"ok": True}])
    hub.routes["/short"] = lambda _: next(answers)
    assert stats.client.json("/short") == {"ok": True}


def test_pages_say_when_they_are_incomplete(stats, hub):
    link = {"Link": '<https://huggingface.co/list?p=1>; rel="next"'}
    hub.routes["/list"] = (200, [1], link)
    assert stats.client.pages("/list", max_pages=3) == ([1, 1, 1], False)


def test_find_token(monkeypatch, tmp_path):
    assert find_token() is None
    (tmp_path / "hf-home").mkdir()
    (tmp_path / "hf-home" / "token").write_text("from-file\n")
    assert find_token() == "from-file"
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert find_token() == "from-env"
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    assert find_token() is None
