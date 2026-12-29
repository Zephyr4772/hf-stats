"""Popular models of one kind, judged against a computer's memory."""

import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import NamedTuple

from .client import HubClient
from .context import CONTEXT, Shape, read_shape
from .errors import HFStatsError, RateLimited
from .hardware import VRAM_SHARE
from .overview import expand
from .picker import fits, memory_needed
from .schemas import Runnable, RunnableModel
from .speed import active_billions, tokens_per_second

KINDS = {
    "chat": ("text-generation", "image-text-to-text"),
    "image": ("text-to-image", "image-to-image"),
    "video": ("text-to-video", "image-to-video"),
    "transcribe": ("automatic-speech-recognition",),
    "speak": ("text-to-speech",),
    "music": ("text-to-audio",),
}
# How many models to look at, widening until enough of them run. Without a token the Hub allows
# 500 requests per five minutes, and everything but chat needs one per model.
_STEPS = (40, 100, 240)
_CHAT_STEPS = (400,)
_ROUGH = {"image", "video"}  # memory also depends on resolution and length
_WEIGHTS = re.compile(r"\.(safetensors|bin|pth|pt|ckpt|gguf|onnx|nemo)$", re.IGNORECASE)
_SHARD = re.compile(r"-\d{5}-of-\d{5}$")
_PARTS = re.compile(r"^(transformer|unet|prior|decoder|vae|audio_vae|vocoder|connectors"
                    r"|text_encoder|image_encoder|language_model)(_\d)?$")
_MAIN = ("model", "diffusion_pytorch_model", "pytorch_model")
_PARTIAL = {"diffusion-single-file", "comfyui", "gguf"}
_APPLE = {"mlx", "coreml"}
_COPY = re.compile(r"-(NVFP4|FP8|INT[48]|AWQ|GPTQ|W4A16|[48]bit)$", re.IGNORECASE)
_TOO_SMALL = 5 * 10**6  # bytes; the real weights must be somewhere else
_FOUR_BIT = 0.6  # bytes per parameter
_READ_AT_MOST = 40  # models whose files we look into when no number is asked for
_ORDER = {"yes": 0, "maybe": 1, "no": 2, "unknown": 3}


def runnable(client: HubClient, kind: str, ram: int | None, vram: int | None = None,
             offload: bool = False, limit: int | None = None,
             everything: bool = True, context: int = CONTEXT,
             gpu: str | None = None) -> Runnable:
    """`ram` and `vram` are bytes, `context` is tokens and `gpu` is a name, used for speed.

    Without `everything`, only models that run or might.
    """
    if kind not in KINDS:
        raise HFStatsError(f"Choose a kind from {', '.join(KINDS)}.")
    if limit is not None and limit < 1:
        raise HFStatsError("The number to list must be above 0.")
    if context < 1:
        raise HFStatsError("The conversation length must be above 0.")
    if not ram and not vram:
        raise HFStatsError("Say how much memory the computer has, such as --ram 16.")
    lists = [(task, sort) for task in KINDS[kind] for sort in ("trendingScore", "downloads")]
    room = _Room(ram, vram, offload)
    raws: dict[str, dict] = {}
    judged: dict[str, RunnableModel] = {}

    def fetch(which: tuple[str, str], count: int) -> list[dict]:
        params = [("pipeline_tag", which[0]), ("sort", which[1]), ("limit", str(count)),
                  *expand("downloads", "likes", "tags", "library_name", "safetensors", "gated",
                          "createdAt")]
        if kind == "chat":
            params.append(("filter", "conversational"))
        return client.json("/api/models", params, ttl=3600)

    with ThreadPoolExecutor(8) as pool:
        for step in _CHAT_STEPS if kind == "chat" else _STEPS:
            for rows in pool.map(fetch, lists, [step // len(lists)] * len(lists)):
                raws |= {r["id"]: r for r in rows if not _is_add_on(r, kind)}
            if kind == "chat":
                raws = {id: r for id, r in raws.items()
                        if not (_COPY.search(id) and _COPY.sub("", id) in raws)}
            new = [r for id, r in raws.items() if id not in judged]
            judged |= {m.id: m for m in pool.map(lambda r: _judge(client, r, kind, room), new)}
            if sum(m.runs in ("yes", "maybe") for m in judged.values()) >= (limit or 5):
                break

    now = datetime.now(timezone.utc)

    def ranked() -> list[RunnableModel]:
        return sorted(judged.values(),
                      key=lambda m: (_ORDER[m.runs], -_score(raws[m.id], m, room, kind, now)))

    models = ranked()
    if kind == "chat":
        # Reading files takes a request each, so only look into the ones about to be listed. The
        # conversation can push some out, which brings others in, until the list settles.
        seen: set[str] = set()
        with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(8) as files:
            while True:
                new = [m.id for m in models[:limit or _READ_AT_MOST]
                       if m.id not in seen and m.runs in ("yes", "maybe")]
                if not new:
                    break
                seen.update(new)
                shapes = pool.map(lambda id: read_shape(client, raws[id], files), new)
                for id, shape in zip(new, shapes, strict=True):
                    judged[id] = _chat(client, raws[id], kind, room, shape, context)
                    judged[id].tokens_per_second = _speed(judged[id], shape, room, gpu)
                models = ranked()
    chosen = [m for m in models if everything or m.runs in ("yes", "maybe")][:limit]
    notes = [f"Checked {len(models)} trending and popular models. Sizes are estimates."]
    if kind == "chat":
        notes = [f"Estimates for 4-bit versions of {len(models)} trending and popular models, "
                 "strongest first by size, age and popularity."]
    elif kind in _ROUGH:
        notes.append("Large images need more memory." if kind == "image" else
                     "Longer and larger videos need more memory.")
        if not vram:
            notes.append(f"Without a GPU, making {'one image' if kind == 'image' else 'a video'} "
                         "can take very long.")
    return Runnable(kind=kind, ram=ram, vram=vram, offload=offload, models=chosen, notes=notes,
                    gpu=gpu, context=context if kind == "chat" else None,
                    counts={name: sum(m.runs == name for m in models) for name in _ORDER},
                    more_with_offload=0 if offload else sum(
                        m.where is None and m.memory_estimate is not None
                        and fits(m.memory_estimate, ram, vram, True) == "split" for m in models))


class _Room(NamedTuple):
    ram: int | None
    vram: int | None
    offload: bool

    def where(self, need: int) -> str | None:
        found = fits(need, *self)
        return found if found in _WHERE else None


def _score(raw: dict, model: RunnableModel, room: _Room, kind: str, now: datetime) -> float:
    """What to show first. A rule of thumb for usefulness, not a measure of quality."""
    created = raw.get("createdAt")
    age = (now - datetime.fromisoformat(created.replace("Z", "+00:00"))).days / 365 if created \
        else 2.0
    score = math.log10((model.downloads_30d or 0) + 1) + math.log10((model.likes or 0) + 1)
    score -= min(age, 4) * 1.5
    if model.where is None or (model.where == "ram" and room.vram):
        score -= 4  # needs extra work, or leaves the GPU idle
    if kind == "chat" and model.parameters:
        billions = model.parameters / 1e9
        if model.where != "gpu":
            # Slow outside a GPU, so size stops helping early. Names like 26B-A4B say that only
            # 4B is active at once, which is what sets the speed.
            busy = active_billions(model.id) or billions
            billions = min(billions, 9) if busy > 9 else billions
            score -= max(0.0, busy - 9) * 0.1
        score += 2 * math.log2(max(billions, 0.1))
    return score


def _is_add_on(raw: dict, kind: str) -> bool:
    """LoRAs need another model to work, and compressed chat copies repeat the original."""
    tags = [t for t in raw.get("tags") or [] if isinstance(t, str)]
    return ("lora" in tags or any(t.startswith("base_model:adapter:") for t in tags)
            or (kind == "chat" and any(t.startswith("base_model:quantized:") for t in tags)))


def _model(raw: dict, runs: str, why: str, need: int | None = None,
           where: str | None = None, room: _Room | None = None) -> RunnableModel:
    on_gpu = None
    if need and where in ("gpu", "split") and room:
        on_gpu = min(need, int((room.vram or 0) * VRAM_SHARE))
    return RunnableModel(
        id=raw["id"], downloads_30d=raw.get("downloads"), likes=raw.get("likes"),
        gated=bool(raw.get("gated")), memory_estimate=need, runs=runs, why=why, where=where,
        parameters=(raw.get("safetensors") or {}).get("total"), gpu_memory=on_gpu,
        ram_memory=need - (on_gpu or 0) if need and where in ("split", "ram") else None)


_WHERE = {"gpu": "on your GPU", "split": "split between GPU and memory", "ram": "in memory"}


def _judge(client: HubClient, raw: dict, kind: str, room: _Room) -> RunnableModel:
    if raw.get("library_name") in _APPLE:
        return _model(raw, "unknown", "made for Apple computers")
    return (_chat if kind == "chat" else _other)(client, raw, kind, room)


def _speed(model: RunnableModel, shape: Shape | None, room: _Room,
           gpu: str | None) -> tuple[float, float] | None:
    active = active_billions(model.id)
    if not model.where or not model.memory_estimate or not model.parameters:
        return None
    if not active and (shape is None or shape.experts):
        return None  # only part of it may work on each token, and we can't tell how much
    return tokens_per_second((active * 1e9 if active else model.parameters) * _FOUR_BIT,
                             bool(active), model.where,
                             (model.gpu_memory or 0) / model.memory_estimate, gpu)


def _chat(client: HubClient, raw: dict, kind: str, room: _Room, shape: Shape | None = None,
          context: int = 0) -> RunnableModel:
    model = _chat_fit(raw, room, shape.memory(context) if shape else 0)
    if shape and model.memory_estimate:
        model.context_memory = shape.memory(context)
        model.at_most = not shape.sure
    return model


def _chat_fit(raw: dict, room: _Room, conversation: int) -> RunnableModel:
    parameters = (raw.get("safetensors") or {}).get("total")
    if not parameters:
        return _model(raw, "unknown", "doesn't report its size")
    need = memory_needed(parameters * _FOUR_BIT) + conversation
    where = room.where(need)
    if where:
        return _model(raw, "yes", _WHERE[where], need, where, room)
    if room.ram and need <= room.ram * 0.9:
        return _model(raw, "maybe", "close to your limit", need)
    return _model(raw, "no", "even at 4-bit", need)


def _other(client: HubClient, raw: dict, kind: str, room: _Room) -> RunnableModel:
    if raw.get("library_name") in _PARTIAL:
        return _model(raw, "unknown", "needs parts from another repo")
    try:
        entries, complete = client.pages(f"/api/models/{raw['id']}/tree/main",
                                         {"recursive": "true", "limit": 1000}, max_pages=2,
                                         ttl=86400)
    except RateLimited:
        raise  # or every model left would look unknown
    except HFStatsError:
        return _model(raw, "unknown", "couldn't read its files")
    files = {e["path"]: e.get("size") or 0 for e in entries
             if e.get("type") == "file" and _WEIGHTS.search(e.get("path", ""))}
    everything = sum(files.values())
    if everything < _TOO_SMALL or not complete:
        return _model(raw, "unknown", "no model files found" if complete else "too many files")
    pipeline = any(e.get("path") == "model_index.json" for e in entries)
    exact, least = _loaded(files, pipeline, raw.get("library_name"))
    if kind in _ROUGH and not pipeline:
        # These need several parts, and a lone file is often just one of them.
        exact, least = None, exact or least
    if exact is None:
        need = memory_needed(everything)
        where = room.where(need)
        if where and kind not in _ROUGH:  # even loading every file would fit
            result = _model(raw, "yes", _WHERE[where], need, where, room)
            result.at_most = True
            return result
        if least and _too_big(least, room):
            return _model(raw, "no", "even at half the size", memory_needed(least))
        return _model(raw, "unknown", "may need other parts" if kind in _ROUGH
                      else "has several versions or parts")
    need = memory_needed(exact)
    where = room.where(need)
    if where:
        return _model(raw, "maybe" if kind in _ROUGH else "yes", _WHERE[where], need, where,
                      room)
    if not _too_big(exact, room):
        return _model(raw, "maybe", "if compressed", need)
    return _model(raw, "no", "even at half the size", need)


def _too_big(size: int, room: _Room) -> bool:
    """Too big even at half the size, since many files are stored more precisely than needed."""
    return room.where(memory_needed(size / 2)) is None


def _loaded(files: dict[str, int], pipeline: bool,
            library: str | None) -> tuple[int | None, int | None]:
    """Bytes a model loads when the layout makes that clear, and the least it could be."""
    folders: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path, size in files.items():
        folder, _, name = path.rpartition("/")
        stem, _, kind = name.rpartition(".")
        folders[folder][f"{_SHARD.sub('', stem)}.{kind.lower()}"] += size

    def main(folder: str) -> int | None:
        return next((folders[folder][f"{stem}.{kind}"] for kind in ("safetensors", "bin")
                     for stem in _MAIN if f"{stem}.{kind}" in folders[folder]), None)

    if pipeline:
        parts = [main(f) for f in list(folders) if _PARTS.match(f)]
        core = any(re.match(r"(transformer|unet)(_\d)?$", f) for f in folders)
        if parts and core and None not in parts:
            return sum(parts), None
        return None, None
    root = main("") if "" in folders else None
    if root and library == "transformers":
        return root, None
    if len(files) == 1:
        return sum(files.values()), None
    return None, root
