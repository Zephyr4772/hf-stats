import httpx
import pytest

from hf_stats_core import HFStatsError, NotFound, Unavailable


def test_model(stats):
    r = stats.show("acme/tiny")
    assert (r.type, r.downloads_30d, r.downloads_all_time, r.likes) == ("model", 1234, 56789, 7)
    assert r.trending_score == 0 and r.license == "mit" and r.papers == ["1234.5678"]
    assert r.parameters.total == 1000 and r.parameters.source == "safetensors"
    assert r.files.current_size == 4100 and r.files.count.value == 2
    assert r.commits.total == 1 and r.commits.last_365d.value in (0, 1)
    d = r.discussions
    assert (d.open, d.closed, d.open_prs, d.closed_prs) == (1, 5, 3, 1)
    assert r.linked_spaces.count.value == 1 and not r.linked_spaces.count.at_least
    assert r.missing == {}


def test_space_has_no_downloads_rather_than_zero(stats):
    r = stats.show("acme/demo")
    assert r.type == "space" and r.downloads_30d is None and r.downloads_all_time is None
    assert "downloads" in r.missing and r.space.hardware == "cpu-basic"


def test_unknown_values_stay_unknown(stats, hub):
    raw = dict(hub.routes["/api/models/acme/tiny"])
    for key in ("safetensors", "downloads", "downloadsAllTime", "usedStorage"):
        raw.pop(key)
    raw["tags"], raw["cardData"] = [], None
    hub.routes["/api/models/acme/tiny"] = raw
    r = stats.show("acme/tiny")
    assert r.parameters is r.downloads_30d is r.downloads_all_time is r.storage_used is None
    assert {"parameters", "downloads_30d", "downloads_all_time", "license"} <= set(r.missing)


def test_one_failed_section_does_not_sink_the_rest(stats, hub):
    hub.routes["/api/models/acme/tiny/commits/main"] = (401, {}, {"X-Error-Code": "GatedRepo"})
    hub.routes["/api/models/acme/tiny/scan"] = {"scansDone": False}
    r = stats.show("acme/tiny")
    assert r.commits is None and "gated" in r.missing["commits"]
    assert r.files_with_security_issues is None and r.files is not None


def test_truncated_listings_are_marked(stats, hub):
    more = {"Link": '<https://huggingface.co/next>; rel="next"'}
    api = "/api/models/acme/tiny"
    hub.routes[f"{api}/tree/main"] = (200, hub.routes[f"{api}/tree/main"], more)
    hub.routes["/next"] = (200, [], more)
    hub.routes[f"{api}/treesize/main"] = {"size": 10**9}
    hub.routes["/api/spaces"] = (200, [{"id": "acme/demo", "likes": 1}], more)
    r = stats.show(f"models/{'acme/tiny'}")
    assert not r.files.complete and r.files.count.at_least and r.files.current_size == 10**9
    assert r.linked_spaces.count.at_least


def test_type_detection(stats, hub):
    hub.routes["/api/spaces/acme/tiny"] = dict(hub.routes["/api/spaces/acme/demo"], id="acme/tiny")
    assert stats.show("acme/tiny").same_id_as == ["space"]
    assert stats.badge("acme/tiny", "space", "likes").value == "9"
    with pytest.raises(NotFound, match="may be private"):
        stats.show("acme/nope")


def test_outage_is_not_reported_as_missing_repo(stats, hub):
    hub.routes["/api/models/acme/data"] = httpx.ConnectError("down")
    with pytest.raises(Unavailable):
        stats.show("acme/data")


def test_viewer_partial_and_estimated(stats, hub):
    size = {"dataset": {"num_rows": 10, "estimated_num_rows": 99},
            "configs": [{"num_columns": 2}, {"num_columns": 3}], "splits": [{}]}
    hub.routes["datasets-server.huggingface.co/size"] = {"size": size, "pending": [1]}
    v = stats.show("acme/data").viewer
    assert v.rows == 99 and v.rows_estimated and v.columns is None and not v.complete


def test_compare(stats):
    result = stats.compare(["acme/tiny", "acme/data"])
    assert [r.type for r in result.repos] == ["model", "dataset"]
    with pytest.raises(HFStatsError):
        stats.compare(["acme/tiny"])


def test_tree_handles_loops_and_private_parents(stats, hub):
    hub.routes["/api/models/acme/base"] = {
        "id": "acme/base", "downloads": 5, "likes": 1,
        "baseModels": {"relation": "merge", "models": [{"id": "acme/tiny"}, {"id": "x/hidden"}]}}
    hub.routes["/api/models/acme/kid"] = {"id": "acme/kid", "childrenModelCount": {"merge": 1}}
    hub.routes["/api/models"] = [{"id": "acme/kid", "downloads": 3, "likes": 0},
                                 {"id": "acme/tiny", "downloads": 3, "likes": 0}]
    t = stats.tree("acme/tiny", depth=2)
    assert [p.id for p in t.parents] == ["acme/base"]
    hidden = t.parents[0].children
    assert [n.id for n in hidden] == ["x/hidden"] and hidden[0].downloads_30d is None
    assert [n.id for n in t.root.children] == ["acme/kid"] and t.root.children[0].children == []


def test_tree_for_datasets_and_spaces(stats, hub):
    hub.routes["/api/models"] = [{"id": "acme/tiny", "downloads": 1, "likes": 0}]
    root = stats.tree("acme/data").root
    assert root.child_counts == {"used by models": 1, "used by spaces": 1}
    assert stats.tree("acme/demo").root.children[0].id == "acme/tiny"


def test_profile(stats, hub):
    hub.routes["/api/users/ann/overview"] = {"user": "ann", "fullname": "Ann", "numFollowers": 2}
    hub.routes["/api/models"] = [
        {"id": "ann/a", "downloads": 10, "downloadsAllTime": 100, "likes": 1, "private": True},
        {"id": "ann/b", "likes": 1}]
    p = stats.profile("ann")
    assert (p.kind, p.downloads_30d, p.downloads_all_time, p.likes) == ("user", 10, 100, 11)
    assert p.includes_private and any("1 repos did not report" in n for n in p.notes)
    with pytest.raises(NotFound):
        stats.profile("nobody")


def test_profile_falls_back_to_org_and_own_token(stats, make, hub):
    hub.routes["/api/users/acme/overview"] = (404, {}, {})
    hub.routes["/api/organizations/acme/overview"] = {"name": "acme"}
    assert stats.profile("acme").kind == "org"
    with pytest.raises(HFStatsError, match="HF_TOKEN"):
        stats.profile()
    hub.routes["/api/whoami-v2"] = {"name": "acme"}
    assert make(token="t").profile().name == "acme"


def test_deep_trees_stay_inside_the_rate_limit(stats, hub):
    made = iter(range(100_000))
    counts = {"childrenModelCount": {"finetune": 9, "merge": 9, "adapter": 9, "quantized": 9}}
    listing = lambda _: [{"id": f"kid/m{next(made)}", "downloads": 1, "likes": 0}  # noqa: E731
                         for _ in range(10)]
    known = dict(hub.routes, **{"/api/models": listing})

    class Anything(dict):
        def get(self, key, default=None):
            return known.get(key, counts if str(key).startswith("/api/models/kid/") else default)

    hub.routes = Anything()
    tree = stats.tree("acme/tiny", top=10, depth=3)
    assert len(hub.requests) < 80
    assert sum("cut short" in n for n in tree.notes) == 1


def test_cached_answers_keep_their_real_time(make):
    first = make(cache=True).show("acme/tiny")
    assert make(cache=True).show("acme/tiny").fetched_at == first.fetched_at


def test_viewer_failure_gives_the_real_reason(stats, hub):
    hub.routes["datasets-server.huggingface.co/size"] = httpx.ConnectError("down")
    assert "Could not reach" in stats.show("acme/data").missing["viewer"]
