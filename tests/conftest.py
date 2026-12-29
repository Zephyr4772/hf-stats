"""A fake Hub. Tests never touch the network unless marked `live`."""

import re

import httpx
import pytest

from hf_stats_core import HFStats
from hf_stats_core.cache import Cache

MODEL = {
    "id": "acme/tiny", "author": "acme", "createdAt": "2025-01-01T00:00:00.000Z",
    "lastModified": "2025-02-01T00:00:00.000Z", "likes": 7, "downloads": 1234,
    "downloadsAllTime": 56789, "trendingScore": 0, "private": False, "gated": False,
    "usedStorage": 5000, "sha": "abc", "library_name": "transformers",
    "pipeline_tag": "text-generation",
    "tags": ["license:mit", "arxiv:1234.5678", "dataset:acme/data", "en"],
    "cardData": {"license": "mit", "language": "en"},
    "safetensors": {"total": 1000, "parameters": {"F32": 1000}},
    "config": {"architectures": ["TinyLM"]},
    "baseModels": {"relation": "finetune", "models": [{"id": "acme/base"}]},
    "childrenModelCount": {"finetune": 2, "merge": 0},
}
DATASET = {"id": "acme/data", "author": "acme", "likes": 3, "downloads": 50,
           "downloadsAllTime": 500, "tags": ["language:en", "license:mit"], "private": False}
SPACE = {"id": "acme/demo", "author": "acme", "likes": 9, "sdk": "gradio", "tags": [],
         "models": ["acme/tiny"], "datasets": [], "private": False,
         "runtime": {"stage": "RUNNING", "hardware": {"current": "cpu-basic"}}}
TREE = [{"type": "directory", "path": "sub", "size": 0},
        {"type": "file", "path": "model.safetensors", "size": 4000},
        {"type": "file", "path": "sub/README.md", "size": 100}]
COMMITS = [{"id": "c1", "title": "[bold]hi\x1b[31m", "date": "2025-02-01T00:00:00.000Z",
            "authors": [{"user": "ann"}]}]


class FakeHub:
    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.routes: dict[str, object] = {}
        for kind, raw in (("models", MODEL), ("datasets", DATASET), ("spaces", SPACE)):
            api = f"/api/{kind}/{raw['id']}"
            self.routes |= {api: raw, f"{api}/tree/main": TREE,
                            f"{api}/scan": {"scansDone": True, "filesWithIssues": []},
                            f"{api}/commits/main": (200, COMMITS, {"X-Total-Count": "1"}),
                            f"{api}/discussions": self._discussions}
        self.routes["/api/spaces"] = [{"id": "acme/demo", "likes": 9}]
        self.routes["/api/models"] = []
        self.routes["/api/datasets"] = []

    @staticmethod
    def _discussions(request):
        prs = request.url.params.get("type") == "pull_request"
        return {"discussions": [], "count": 4 if prs else 10,
                "numClosedDiscussions": 1 if prs else 6}

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = self.routes.get(f"{request.url.host}{request.url.path}",
                                self.routes.get(request.url.path))
        if route is None:
            return httpx.Response(401, json={"error": "Invalid username or password."})
        if callable(route):
            route = route(request)
        if isinstance(route, httpx.Response):
            return route
        if isinstance(route, Exception):
            raise route
        status, body, headers = route if isinstance(route, tuple) else (200, route, {})
        return httpx.Response(status, json=body, headers=headers)


@pytest.fixture
def hub():
    return FakeHub()


@pytest.fixture
def make(hub, tmp_path):
    made = []

    def build(token=None, cache=False):
        stats = HFStats(token=token, cache=Cache(tmp_path / "cache", enabled=cache),
                        transport=httpx.MockTransport(hub))
        made.append(stats)
        return stats

    yield build
    for stats in made:
        stats.client.close()


@pytest.fixture
def stats(make):
    return make()


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr("hf_stats_core.client.time.sleep", lambda s: None)
    monkeypatch.setenv("HF_STATS_CACHE", str(tmp_path / "env-cache"))
    monkeypatch.setenv("HF_STATS_WATCHLIST", str(tmp_path / "watchlist.json"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)


def ranged(content: bytes):
    """Serve bytes the way the Hub does for Range requests."""
    def handler(request: httpx.Request) -> httpx.Response:
        start, end = re.match(r"bytes=(\d*)-(\d*)", request.headers["range"]).groups()
        size = len(content)
        first = int(start) if start else max(0, size - int(end))
        last = min(int(end), size - 1) if start else size - 1
        return httpx.Response(206, content=content[first:last + 1],
                              headers={"Content-Range": f"bytes {first}-{last}/{size}"})
    return handler


