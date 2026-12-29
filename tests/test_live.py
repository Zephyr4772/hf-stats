"""Checks that the real Hub still answers the way we expect. Run with `pytest -m live`."""

import pytest

from hf_stats_core import HFStats
from hf_stats_core.cache import Cache

pytestmark = pytest.mark.live


@pytest.fixture
def live():
    with HFStats(cache=Cache(enabled=False)) as stats:
        yield stats


@pytest.mark.parametrize("repo", ["openai-community/gpt2", "datasets/rajpurkar/squad",
                                  "spaces/mteb/leaderboard"])
def test_show(live, repo):
    r = live.show(repo)
    allowed = {"downloads", "viewer", "license"}
    assert set(r.missing) <= allowed and r.likes and r.commits.total and r.files.current_size
    if r.type != "space":
        assert r.downloads_30d and r.downloads_all_time >= r.downloads_30d


def test_both_history_sources_agree(live):
    api = live.history("openai-community/gpt2", days=10)
    files = live.history("openai-community/gpt2", days=10, third_party=False)
    assert api.source != files.source
    a = {p.day: (p.downloads_30d, p.downloads_all_time) for p in api.points}
    b = {p.day: (p.downloads_30d, p.downloads_all_time) for p in files.points}
    shared = a.keys() & b.keys()
    assert shared and all(a[d] == b[d] for d in shared)


def test_tree_and_profile(live):
    tree = live.tree("Qwen/Qwen2.5-0.5B-Instruct", top=1)
    assert tree.parents[0].id == "Qwen/Qwen2.5-0.5B" and tree.root.children
    assert live.profile("Qwen").kind == "org"
