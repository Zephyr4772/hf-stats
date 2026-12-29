"""find, pick, watch, trends and the certificate fallback."""

import json
import ssl
from datetime import date, timedelta

import httpx
import pytest

from conftest import COMMITS, MODEL
from hf_stats_core import HFStatsError, RateLimited, Unavailable, hardware
from hf_stats_core.client import HubClient
from hf_stats_core.history import build_points, milestones, trend
from hf_stats_core.watching import Watchlist

GB = 10**9


def files(hub, repo: str, sizes: dict[str, float], **extra) -> None:
    hub.routes[f"/api/models/{repo}"] = MODEL | {"id": repo} | extra
    hub.routes[f"/api/models/{repo}/tree/main"] = [
        {"type": "file", "path": path, "size": int(gb * GB)} for path, gb in sizes.items()]


def chosen(result) -> str | None:
    return next((v.name for v in result.variants if v.recommended), None)


SIZES = {"m-Q2_K.gguf": 3, "m-Q4_K_M.gguf": 4.7, "m-Q6_K.gguf": 6.3, "m-Q8_0.gguf": 8.1,
         "m-F16.gguf": 15.2, "README.md": 0.1, "mmproj-m-F16.gguf": 0.9}


@pytest.mark.parametrize("ram, vram, best", [
    (16, None, "Q4_K_M"), (6, None, "Q2_K"), (2, None, None), (64, 24, "Q8_0"), (16, 8, "Q6_K"),
    (16, 2, "Q4_K_M"), (None, None, None)])
def test_pick_depends_on_memory(stats, hub, ram, vram, best):
    files(hub, "acme/m", SIZES)
    result = stats.pick("acme/m", ram and ram * hardware.GIB, vram and vram * hardware.GIB)
    assert chosen(result) == best and len(result.variants) == 5
    assert bool(result.commands) == bool(best)
    if best:
        assert result.commands["Ollama"] == f"ollama run hf.co/acme/m:{best}"


def test_pick_joins_split_files_and_skips_incomplete_ones(stats, hub):
    files(hub, "acme/m", {"q4/m-Q4_K_M-00001-of-00002.gguf": 3,
                          "q4/m-Q4_K_M-00002-of-00002.gguf": 1,
                          "m-Q8_0-00001-of-00002.gguf": 4})
    result = stats.pick("acme/m", 64 * hardware.GIB)
    assert [(v.name, v.size) for v in result.variants] == [("Q4_K_M", 4 * GB)]
    assert "Ollama" not in result.commands  # it can't pull split files
    assert result.commands["Just download"].count(".gguf") == 2


def test_pick_ignores_small_helper_models(stats, hub):
    # Seen on the Hub: a 240 MB draft model named just like the 35B one beside it.
    files(hub, "acme/m", {"x/helper-m-Q4_K_M.gguf": 0.24, "MTP/dflash-m-Q8_0.gguf": 0.4,
                          "m-UD-IQ1_S.gguf": 21.9, "m-UD-Q4_K_XL.gguf": 38})
    result = stats.pick("acme/m", 24 * hardware.GIB)
    assert [v.name for v in result.variants] == ["UD-IQ1_S", "UD-Q4_K_XL"]
    assert chosen(result) is None and any("Nothing here fits" in n for n in result.notes)


def test_pick_does_not_choose_between_different_models(stats, hub):
    files(hub, "acme/m", {"small-Q4_K_M.gguf": 1, "large-Q4_K_M.gguf": 3})
    result = stats.pick("acme/m", 64 * hardware.GIB)
    assert chosen(result) is None and not result.commands
    assert any("more than one model" in n for n in result.notes)


def test_pick_borrows_a_conversion_and_says_so(stats, hub):
    files(hub, "other/m-GGUF", SIZES)
    hub.routes["/api/models"] = [{"id": "other/m-GGUF", "downloads": 5}]
    result = stats.pick("acme/tiny", 16 * hardware.GIB)
    assert result.source == "other/m-GGUF" and "someone other" in result.notes[0]
    hub.routes["/api/models"] = []
    with pytest.raises(HFStatsError, match="No GGUF version"):
        stats.pick("acme/tiny")


def test_pick_commands_are_safe_to_paste(stats, hub):
    files(hub, "acme/m", {"m;rm -rf ~;-Q4_K_M.gguf": 1})
    assert stats.pick("acme/m", 16 * hardware.GIB).commands == {}
    files(hub, "acme/voice", {"v-Q4_K_M.gguf": 1}, pipeline_tag="text-to-speech")
    assert list(stats.pick("acme/voice", 16 * hardware.GIB).commands) == ["Just download"]


def test_find_sends_filters_and_drops_unreliable_sizes(stats, hub):
    hub.routes["/api/models"] = [
        {"id": "acme/helper-GGUF", "gguf": {"total": 10}},
        {"id": "acme/real", "safetensors": {"total": 10}, "tags": ["license:mit"]}]
    result = stats.find("x", max_params="3b", license="MIT", task="text-generation")
    assert [(r.id, r.license) for r in result.repos] == [("acme/real", "mit")]
    sent = hub.requests[-1].url.params
    assert (sent["num_parameters"], sent["filter"], sent["pipeline_tag"], sent["search"]) == (
        "max:3B", "license:mit", "text-generation", "x")


@pytest.mark.parametrize("filters", [
    {"max_params": "7 zillion"}, {"gguf": True, "max_params": "7B"}, {"sort": "best"},
    {"repo_type": "dataset", "gguf": True}, {"repo_type": "space", "task": "x"}, {"limit": 0},
    {"repo_type": "space", "query": "x", "sort": "likes"}])
def test_find_refuses_filters_that_would_mislead(stats, hub, filters):
    with pytest.raises(HFStatsError):
        stats.find(**filters)
    assert not hub.requests


def test_watch_reports_changes_since_an_earlier_day(stats, hub, tmp_path):
    stats.watch(["acme/tiny"])
    path = stats.watchlist.path
    body = json.loads(path.read_text())
    before = body["repos"]["model:acme/tiny"][0]
    before |= {"at": "2025-01-15T00:00:00Z", "likes": 2, "commits": 0}
    path.write_text(json.dumps(body))
    hub.routes["/api/models/acme/tiny/commits/main"] = (200, COMMITS, {"X-Total-Count": "1"})
    for _ in range(2):  # looking twice in a day must not wipe what changed
        repo = stats.watch().repos[0]
        assert {c.what: (c.before, c.after) for c in repo.changes} == {
            "likes": (2, 7), "commits": (0, 1)}
        assert len(repo.new_commits) == 1
    assert len(json.loads(path.read_text())["repos"]["model:acme/tiny"]) == 2


def test_watch_survives_a_missing_repo_and_protects_a_damaged_file(stats, hub):
    stats.watch(["acme/tiny", "datasets/acme/data"])
    del hub.routes["/api/models/acme/tiny"]
    gone, fine = stats.watch().repos
    assert gone.error and not fine.error
    assert "1 left" in stats.unwatch(["acme/tiny"]).notes[0]
    with pytest.raises(HFStatsError, match="not on your watchlist"):
        stats.unwatch(["acme/tiny"])
    stats.watchlist.path.write_text("{oops")
    with pytest.raises(HFStatsError, match="can't be read"):
        stats.watch(["acme/tiny"])
    assert stats.watchlist.path.read_text() == "{oops"


def test_an_empty_watchlist_writes_nothing(stats, tmp_path):
    assert "empty" in stats.watch().notes[0]
    assert not Watchlist().path.exists()


def points(per_day: list[int]):
    total, rows = 500, []
    for i, n in enumerate(per_day):
        total += n
        rows.append({"day": str(date(2025, 1, 1) + timedelta(days=i)), "dl_all": total})
    return build_points(rows)


def test_trend_and_milestones():
    steady = points([0] + [100] * 30 + [150] * 30)
    assert trend(steady).change == 0.5 and trend(steady).recent_per_day == 150
    assert trend(steady[-40:]) is None  # too little data is unknown, not zero
    # A missing snapshot changes the days covered, not the rate.
    flat = points([0] + [100] * 60)
    assert trend([p for p in flat if p.day != flat[30].day]).recent_per_day == 100
    assert trend(points([0] * 31 + [10] * 30)).change is None
    assert [(m.downloads, str(m.day)) for m in milestones(steady)] == [(1000, "2025-01-06")]


def test_compare_over_time_keeps_going_when_one_repo_has_no_history(stats, hub):
    today = date.today()
    hub.routes["modelpulse.ifsp.dev/api/model/acme/tiny"] = {"series": {
        "day": [str(today - timedelta(days=2)), str(today - timedelta(days=1))],
        "dl30": [1, 2], "dl_all": [1, 3], "likes": [0, 1]}}
    hub.routes["modelpulse.ifsp.dev/api/dataset/acme/data"] = (404, {"detail": "not tracked"}, {})
    result = stats.compare(["acme/tiny", "acme/data"], days=30)
    assert result.histories[0].downloads_gained == 2 and result.histories[1] is None
    assert result.notes[0].startswith("acme/data:")
    assert stats.compare(["acme/tiny", "acme/data"]).histories == []


def test_impossible_parameter_counts_are_not_shown(stats, hub):
    files(hub, "acme/m", {"m-Q4_K_M.gguf": 20}, safetensors=None, gguf={"total": 26_000_000})
    repo = stats.show("acme/m")
    assert repo.parameters is None and "helper file" in repo.missing["parameters"]


@pytest.mark.parametrize("system_trusts", [True, False])
def test_falls_back_to_the_systems_certificates(monkeypatch, hub, system_trusts):
    def distrust(request):
        raise httpx.ConnectError("refused") from ssl.SSLCertVerificationError("bad issuer")

    client = HubClient(transport=httpx.MockTransport(distrust))
    system = httpx.Client(transport=httpx.MockTransport(hub if system_trusts else distrust))
    monkeypatch.setattr(client, "_use_system_certificates", lambda: system)
    if system_trusts:
        assert client.json("/api/models/acme/tiny")["id"] == "acme/tiny"
    else:
        with pytest.raises(Unavailable, match="isn't trusted"):
            client.json("/api/models/acme/tiny")


def test_memory_is_measured_or_unknown():
    assert hardware.ram() is None or hardware.ram() > 2**28
    assert hardware.vram() is None or hardware.vram() > 2**27


def offer(hub, *models: tuple[str, dict, dict[str, float]]) -> None:
    """Models in the list, each with its files in GB."""
    hub.routes["/api/models"] = [{"id": id, "downloads": 9} | raw for id, raw, _ in models]
    for id, _, sizes in models:
        hub.routes[f"/api/models/{id}/tree/main"] = [
            {"type": "file", "path": path, "size": int(gb * GB)} for path, gb in sizes.items()]


def verdicts(stats, kind, ram=24, vram=None):
    result = stats.runnable(kind, ram * hardware.GIB, vram and vram * hardware.GIB)
    return {m.id: (m.runs, m.why) for m in result.models}


def test_fits_chat(stats, hub):
    def model(billions, **more):
        return {"safetensors": {"total": int(billions * 1e9)}} | more
    offer(hub, ("a/small", model(8), {}), ("a/edge", model(31), {}), ("a/huge", model(400), {}),
          ("a/silent", {}, {}), ("a/mac", model(1, library_name="mlx"), {}),
          ("a/lora", model(1, tags=["lora"]), {}),
          ("a/copy", model(1, tags=["base_model:quantized:a/small"]), {}))
    assert verdicts(stats, "chat") == {
        "a/small": ("yes", "in memory"), "a/edge": ("maybe", "close to your limit"),
        "a/huge": ("no", "even at 4-bit"), "a/silent": ("unknown", "doesn't report its size"),
        "a/mac": ("unknown", "made for Apple computers")}
    assert verdicts(stats, "chat", vram=8)["a/small"] == ("yes", "on your GPU")


def test_fits_image_is_never_certain_and_never_judges_loose_parts(stats, hub):
    def pipeline(transformer, name="diffusion_pytorch_model"):
        return {"model_index.json": 0, "vae/diffusion_pytorch_model.safetensors": 0.3,
                f"transformer/{name}-00001-of-00002.safetensors": transformer / 2,
                f"transformer/{name}-00002-of-00002.safetensors": transformer / 2,
                "transformer/diffusion_pytorch_model.fp16.safetensors": 1,
                "all-in-one.safetensors": 99}
    offer(hub, ("a/ok", {}, pipeline(10)), ("a/tight", {}, pipeline(30)),
          ("a/huge", {}, pipeline(90)), ("a/odd", {}, pipeline(1, "strange")),
          ("a/decoder", {}, {"decoder.safetensors": 3}),
          ("a/parts", {"library_name": "diffusion-single-file"}, {"x.safetensors": 3}),
          ("a/giant", {}, {"model.safetensors": 900}))
    assert verdicts(stats, "image") == {
        "a/ok": ("maybe", "in memory"), "a/tight": ("maybe", "if compressed"),
        "a/huge": ("no", "even at half the size"), "a/odd": ("unknown", "may need other parts"),
        "a/decoder": ("unknown", "may need other parts"),
        "a/parts": ("unknown", "needs parts from another repo"),
        "a/giant": ("no", "even at half the size")}


def test_fits_speech(stats, hub):
    offer(hub, ("a/plain", {"library_name": "transformers"},
                {"model.safetensors": 2, "pytorch_model.bin": 2, "old/model.safetensors": 50}),
          ("a/versions", {}, {"q4.gguf": 1, "q8.gguf": 2}),
          ("a/many", {}, {"small.pt": 5, "large.pt": 40}), ("a/empty", {}, {"tiny.bin": 0.001}))
    result = {m.id: m for m in stats.runnable("speak", 24 * hardware.GIB).models}
    assert {k: m.runs for k, m in result.items()} == {
        "a/plain": "yes", "a/versions": "yes", "a/many": "unknown", "a/empty": "unknown"}
    assert result["a/plain"].memory_estimate == 2.7 * GB and not result["a/plain"].at_most
    assert result["a/versions"].at_most


def test_fits_needs_a_kind_and_some_memory(stats, hub):
    for args in (("cooking", GB), ("chat", None)):
        with pytest.raises(HFStatsError):
            stats.runnable(*args)
    assert not hub.requests


def test_fits_reports_a_rate_limit_instead_of_calling_models_unknown(stats, hub):
    offer(hub, ("a/x", {}, {"model.safetensors": 1}))
    hub.routes["/api/models/a/x/tree/main"] = (429, {}, {"Retry-After": "299"})
    with pytest.raises(RateLimited):
        stats.runnable("speak", 24 * hardware.GIB)


def test_pick_splits_only_when_asked_and_only_when_it_helps(stats, hub):
    files(hub, "acme/m", {"m-Q2_K.gguf": 6, "m-Q4_K_M.gguf": 12, "m-Q8_0.gguf": 22})
    ram, vram = 16 * hardware.GIB, 8 * hardware.GIB
    assert chosen(stats.pick("acme/m", ram, vram)) == "Q2_K"
    better = stats.pick("acme/m", ram, vram, offload=True)
    assert chosen(better) == "Q4_K_M" and any("split" in n for n in better.notes)
    assert chosen(stats.pick("acme/m", ram, 16 * hardware.GIB, offload=True)) == "Q4_K_M"
    assert chosen(stats.pick("acme/m", ram, None, offload=True)) == "Q2_K"


def test_fits_ranks_useful_models_above_tiny_or_repeated_ones(stats, hub):
    def model(billions, downloads, year=2026):
        return {"safetensors": {"total": int(billions * 1e9)}, "downloads": downloads,
                "likes": 500, "createdAt": f"{year}-06-01T00:00:00.000Z"}
    offer(hub, ("a/tiny", model(0.6, 9_000_000), {}), ("a/good", model(9, 2_000_000), {}),
          ("a/good-FP8", model(9, 3_000_000), {}), ("a/old", model(9, 2_000_000, 2023), {}),
          ("a/30B-A3B", model(20, 1_000_000), {}), ("a/dense", model(20, 1_000_000), {}))

    def order(**memory):
        return [m.id for m in stats.runnable("chat", **memory).models]

    no_gpu = order(ram=32 * hardware.GIB)
    assert no_gpu[0] == "a/30B-A3B" and "a/good-FP8" not in no_gpu
    assert no_gpu.index("a/good") < no_gpu.index("a/dense")  # too slow without a GPU
    assert no_gpu.index("a/good") < min(no_gpu.index("a/tiny"), no_gpu.index("a/old"))
    on_gpu = order(ram=32 * hardware.GIB, vram=24 * hardware.GIB)
    assert on_gpu.index("a/dense") < on_gpu.index("a/good")


def test_fits_keeps_looking_until_enough_run(stats, hub):
    def page(request):
        count = int(request.url.params["limit"])
        return [{"id": f"a/m{i}", "downloads": 1} for i in range(count)]
    hub.routes["/api/models"] = page
    for i in range(120):
        hub.routes[f"/api/models/a/m{i}/tree/main"] = [
            {"type": "file", "path": "model.safetensors", "size": GB if i % 10 == 0 else 10**12}]
    assert sum(stats.runnable("speak", 24 * hardware.GIB, limit=2).counts.values()) == 20
    assert sum(stats.runnable("speak", 24 * hardware.GIB, limit=9).counts.values()) == 120
