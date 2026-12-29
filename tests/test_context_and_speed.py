import json

import httpx
import pytest

from conftest import ranged
from hf_stats_core import HFStatsError, hardware
from hf_stats_core.speed import bandwidth, tokens_per_second

GB, GIB = 10**9, 2**30
HOME = {"library_name": "transformers"}


def weights(tensors: dict[str, list[int]]) -> bytes:
    body = json.dumps({"__metadata__": {}} | {
        name: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in tensors.items()}).encode()
    return len(body).to_bytes(8, "little") + body + b"weights" * 50


def attention(layers, width, prefix="model.layers", parts=("k_proj", "v_proj")):
    return {f"{prefix}.{i}.self_attn.{part}.weight": [width, 4096]
            for i in range(layers) for part in parts}


def offer(hub, id, tensors, billions=8, tags=("qwen3",), file="model.safetensors", **raw):
    hub.routes.setdefault("/api/models", []).append(
        {"id": id, "downloads": 9, "tags": list(tags),
         "safetensors": {"total": int(billions * GB)}} | HOME | raw)
    hub.routes[f"/api/models/{id}/tree/main"] = [{"type": "file", "path": file, "size": GB}]
    hub.routes[f"/{id}/resolve/main/{file}"] = ranged(weights(tensors))


def chat(stats, ram=24, vram=None, **options):
    found = stats.runnable("chat", ram * GIB, vram and vram * GIB, **options)
    return {m.id: m for m in found.models}


def test_context_memory_follows_the_layers(stats, hub):
    offer(hub, "a/plain", attention(36, 1024) | attention(20, 999, "visual.layers"))
    offer(hub, "a/fused", {f"model.layers.{i}.self_attn.qkv_proj.weight": [5120, 4096]
                           for i in range(10)}, tags=["phi3"])
    offer(hub, "a/recent", attention(12, 1024, parts=["k_proj"]), tags=["gemma4"])
    offer(hub, "a/new", attention(10, 1024), tags=["brandnew"])
    offer(hub, "a/strange", {"model.layers.0.mixer.weight": [4, 4]})
    result = chat(stats, context=8192)
    per_layer = 2 * 1024 * 2  # keys and values, two bytes each
    assert result["a/plain"].context_memory == 36 * per_layer * 8192
    assert result["a/fused"].context_memory == 10 * 1024 * 2 * 8192
    # Two of twelve layers keep everything. The rest keep the last 1024 and a batch of 512.
    assert result["a/recent"].context_memory == per_layer * (2 * 8192 + 10 * 1536)
    assert result["a/new"].at_most and not result["a/plain"].at_most
    assert result["a/strange"].context_memory is None and result["a/strange"].runs == "yes"


def test_a_long_conversation_can_push_a_model_out(stats, hub):
    offer(hub, "a/m", attention(36, 1024))
    assert chat(stats, ram=16)["a/m"].runs == "yes"
    assert chat(stats, ram=16, context=131072)["a/m"].runs == "no"


def test_only_reads_headers_that_leave_download_counts_alone(stats, hub):
    client = stats.client
    for raw, path in (({"library_name": "diffusers"}, "model.safetensors"),
                      ({}, "model.safetensors"), (HOME, "config.json"), (HOME, "model.gguf"),
                      (HOME, "sub/model.safetensors"), (HOME, "../model.safetensors")):
        with pytest.raises(HFStatsError, match="count as a download"):
            client.header(raw | {"id": "a/m"}, path)
    assert not hub.requests
    offer(hub, "a/gguf", {}, file="m.gguf")
    offer(hub, "a/other", attention(2, 8), library_name="vllm")
    chat(stats)
    assert not [p for p in hub.paths() if "/resolve/" in p]


@pytest.mark.parametrize("name", ["model.safetensors", "model-00001-of-00004.safetensors",
                                  "model.safetensors-00001-of-00004.safetensors"])
def test_long_headers_take_a_second_read(stats, hub, name):
    tensors = attention(3000, 64)
    offer(hub, "a/m", tensors, file=name)
    assert stats.client.header(HOME | {"id": "a/m"}, name) == tensors
    assert len(hub.requests) == 2


def test_never_downloads_a_whole_file(stats, hub):
    offer(hub, "a/m", attention(2, 8))
    read = []

    def body():
        read.append(1)
        yield b"x" * 1000
    hub.routes["/a/m/resolve/main/model.safetensors"] = lambda _: httpx.Response(
        200, content=body())
    assert chat(stats)["a/m"].context_memory is None and not read


def test_damaged_or_locked_files_leave_the_model_listed(stats, hub):
    offer(hub, "a/broken", {})
    hub.routes["/a/broken/resolve/main/model.safetensors"] = ranged(b"\xff" * 400)
    offer(hub, "a/locked", {})
    hub.routes["/a/locked/resolve/main/model.safetensors"] = (
        401, {}, {"X-Error-Code": "GatedRepo"})
    assert {(m.runs, m.context_memory) for m in chat(stats).values()} == {("yes", None)}


def test_gpu_names():
    assert bandwidth("NVIDIA GeForce RTX 4060") == 272
    assert bandwidth("NVIDIA GeForce RTX 4060 Ti") == 288
    assert bandwidth("NVIDIA GeForce RTX 4060 Laptop GPU") == 256
    assert bandwidth("NVIDIA GeForce RTX 4070 SUPER") == 504
    assert bandwidth("Apple M4 Pro") == 273
    for unknown in (None, "", "NVIDIA GeForce RTX 5070 Laptop GPU", "Quadro", "Apple M99"):
        assert bandwidth(unknown) is None


def test_speed_matches_published_results():
    size = 3.83 * GB  # Llama 2 7B at Q4_0 in llama.cpp's own tables
    for gpu, real in (("RTX 4090", 186), ("RTX 3090", 158), ("RTX 4060 Ti", 64),
                      ("RTX 3060", 76)):
        slow, fast = tokens_per_second(size, False, "gpu", 1, gpu)
        assert slow == fast and real / 1.35 < slow < real * 1.35, gpu
    slow, fast = tokens_per_second(size, False, "ram", 0, None)
    split = tokens_per_second(size, False, "split", 0.5, "RTX 4090")
    assert slow < split[0] < fast < split[1]
    assert tokens_per_second(size, False, "gpu", 1, None) is None


def test_speed_is_left_out_when_the_active_part_is_unknown(stats, hub):
    experts = attention(4, 64) | {"model.layers.0.mlp.experts.0.up_proj.weight": [8, 8]}
    offer(hub, "a/mystery", experts)
    offer(hub, "a/30B-A3B", experts)
    offer(hub, "a/dense", attention(4, 64))
    speeds = {id: m.tokens_per_second for id, m in chat(stats).items()}
    assert speeds["a/mystery"] is None and speeds["a/30B-A3B"] and speeds["a/dense"]


def test_memory_is_divided_between_gpu_and_ram(stats, hub):
    offer(hub, "a/big", attention(4, 64), billions=20)
    offer(hub, "a/small", attention(4, 64), billions=4)
    result = chat(stats, ram=16, vram=8, offload=True)
    big, small = result["a/big"], result["a/small"]
    assert big.gpu_memory == int(8 * GIB * hardware.VRAM_SHARE)
    assert big.gpu_memory + big.ram_memory == big.memory_estimate
    assert small.gpu_memory == small.memory_estimate and small.ram_memory is None


def test_reads_the_gpu_name(monkeypatch):
    class Done:
        returncode, stdout = 0, "8188, NVIDIA GeForce RTX 4060 Laptop GPU\n2048, Old card\n"
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: Done)
    assert hardware.gpu() == ("NVIDIA GeForce RTX 4060 Laptop GPU", 8188 * 2**20)
    assert hardware.vram() == 8188 * 2**20
    Done.returncode = 4  # what a switched-off laptop GPU gives
    assert hardware.gpu() is None


def test_pick_leaves_room_for_the_conversation(stats, hub):
    offer(hub, "a/base", attention(36, 1024))
    base = hub.routes["/api/models"][0]
    hub.routes["/api/models/a/base"] = base
    hub.routes["/api/models/b/gguf"] = {
        "id": "b/gguf", "pipeline_tag": "text-generation", "library_name": "gguf",
        "tags": ["base_model:quantized:a/base"]}
    hub.routes["/api/models/b/gguf/tree/main"] = [
        {"type": "file", "path": f"m-{name}.gguf", "size": int(gb * GB)}
        for name, gb in (("Q4_K_M", 4), ("Q6_K", 6))]

    def best(**options):
        result = stats.pick("b/gguf", 24 * GIB, 8 * GIB, **options)
        chosen = next(v for v in result.variants if v.recommended)
        return chosen.name, chosen.memory_estimate, result
    name, need, result = best(context=512)
    assert name == "Q6_K" and need == 6.6 * GB + GB // 2 + 36 * 4096 * 512
    name, _, result = best()  # the default leaves room for 8K tokens, which Q6 no longer has
    assert name == "Q4_K_M" and result.context == 8192
    assert any("8,192 tokens" in n for n in result.notes)
    del hub.routes["/api/models/a/base"]
    name, _, result = best()
    assert name == "Q6_K" and result.context is None
    assert any("isn't included" in n for n in result.notes)
