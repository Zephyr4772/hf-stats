"""Which file of a model to download, given a computer's memory."""

import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .client import HubClient
from .context import CONTEXT, Shape, read_shape
from .errors import HFStatsError, RateLimited
from .hardware import RAM_SHARE, VRAM_SHARE
from .overview import expand, fetch_raw
from .refs import RepoRef
from .schemas import Pick, Variant

GB = 10**9
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")
_QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|TQ\d(?:_\d)?|BF16|FP?16|F32"
                    r"|MXFP\d(?:_MOE)?))$", re.IGNORECASE)
_HELPER = re.compile(r"mmproj|imatrix|(?:^|[-_./])(?:mtp|draft|dflash|eagle3?)(?:[-_./]|$)",
                     re.IGNORECASE)
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")  # what we'll put in a command to paste
_CHAT_TASKS = {"text-generation", "image-text-to-text", "any-to-any"}
_FULL = {"F16", "FP16", "BF16", "F32"}


def pick(client: HubClient, ref: RepoRef, ram: int | None = None,
         vram: int | None = None, offload: bool = False, context: int = CONTEXT) -> Pick:
    """`ram` and `vram` are bytes. Without them the options are listed but not judged.

    `context` is how many tokens of conversation to leave room for, if it's a chat model.
    """
    repo_type, raw, _ = fetch_raw(client, ref)
    if repo_type != "model":
        raise HFStatsError(f"'{raw['id']}' is a {repo_type}. Only models have files to pick from.")
    repo_id = raw["id"]
    chat = raw.get("pipeline_tag") in _CHAT_TASKS or "conversational" in (raw.get("tags") or [])
    out = Pick(id=repo_id, source=repo_id, ram=ram, vram=vram)
    variants = _variants(client, repo_id)
    if not variants:
        rows = client.json("/api/models", [
            ("filter", f"base_model:quantized:{repo_id}"), ("filter", "gguf"),
            ("sort", "downloads"), ("limit", "3"), *expand("downloads")])
        for row in rows:
            variants = _variants(client, row["id"])
            if variants:
                out.source = row["id"]
                out.notes.append(f"{repo_id} has no GGUF files, so these come from "
                                 f"{row['id']}, a popular GGUF version of it. It may be made "
                                 "by someone other than the model's author.")
                break
    if not variants:
        raise HFStatsError(f"No GGUF version of '{repo_id}' was found, so there is nothing to "
                           "pick from. Try 'hf-stats show' for its files, or its model card.")
    several = len({_model_name(v) for v in variants if v.name}) > 1
    shape = _shape(client, raw) if chat and not several else None
    conversation = shape.memory(context) if shape else 0
    out.context = context if shape else None
    for v in variants:
        v.memory_estimate = memory_needed(v.size) + conversation
        v.fits = fits(v.memory_estimate, ram, vram, offload)
    out.variants = variants
    best = None if several else _best(variants, ram, vram)
    if several:
        out.notes.append("This repo holds files for more than one model, so nothing is picked "
                         "for you. Choose the model by its file name.")
    if best:
        best.recommended = True
        unique = sum(v.name == best.name for v in variants) == 1
        out.commands = _commands(out.source, best, chat and unique)
        if not chat:
            out.notes.append("This isn't listed as a chat model, so Ollama and llama.cpp may not "
                             "run it. Check its model card for the right app.")
    out.notes.append("Memory is an estimate: file size plus 10% and 0.5 GB. A quarter of normal "
                     "memory is kept free.")
    if shape:
        most = "" if shape.sure else "up to "
        out.notes.append(f"That includes {most}{conversation / 2**30:.1f} GB for a conversation "
                         f"of {context:,} tokens. Use --context to change that.")
    elif chat and not several:
        out.notes.append("Conversation memory isn't included, because it couldn't be read. "
                         "Long chats need more, sometimes several GB.")
    if best and best.fits == "gpu" and (_bits(best) or 99) <= 8:
        out.notes.append("The pick is the largest file up to 8-bit that fits on your GPU.")
    elif best and best.fits == "split":
        out.notes.append("The pick is split between your GPU and normal memory, which is slower "
                         "than using the GPU alone.")
    elif best and (_bits(best) or 99) <= 4:
        out.notes.append("Without room on a GPU, the pick is 4-bit or smaller, because bigger "
                         "files are slower on a processor. Fitting isn't the same as fast.")
    elif best:
        out.notes.append("The pick is the smallest version that fits.")
    elif not several and any(v.fits for v in variants):
        out.notes.append("Nothing here fits this computer's memory."
                         if all(v.fits == "no" for v in variants) else
                         "Nothing is picked, because the versions that fit don't say how "
                         "compressed they are.")
    return out


def _shape(client: HubClient, raw: dict) -> Shape | None:
    """Of this model, or of the one it was compressed from, which has the files that tell."""
    with ThreadPoolExecutor(8) as pool:
        shape = read_shape(client, raw, pool)
        original = next((t.removeprefix("base_model:quantized:") for t in raw.get("tags") or []
                         if t.startswith("base_model:quantized:")), None)
        if shape or not original:
            return shape
        try:
            found = client.json(f"/api/models/{RepoRef(original, 'model').id}",
                                expand("library_name", "tags"), ttl=86400)
        except RateLimited:
            raise
        except HFStatsError:
            return None
        return read_shape(client, found, pool)


def _variants(client: HubClient, repo_id: str) -> list[Variant]:
    entries, _ = client.pages(f"/api/models/{repo_id}/tree/main",
                              {"recursive": "true", "limit": 1000}, max_pages=3)
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        path = e.get("path", "")
        if e.get("type") == "file" and path.lower().endswith(".gguf") and not _HELPER.search(path):
            groups[_SHARD.sub("", path[:-5])].append(e)
    found = []
    for stem, files in groups.items():
        shard = _SHARD.search(files[0]["path"][:-5])
        if len(files) != (int(shard.group(2)) if shard else 1):
            continue  # an incomplete upload can't be run
        quant = _QUANT.search(stem.rsplit("/", 1)[-1])
        found.append(Variant(name=quant.group(1).upper() if quant else None,
                             files=sorted(f["path"] for f in files),
                             size=sum(f.get("size") or 0 for f in files)))
    # Some repos carry small speed-up models named just like the real one. Weights take roughly
    # the number of bits in the name, so anything far below the biggest model is not it.
    weights = {id(v): v.size / (_bits(v) or 4) for v in found}
    biggest = max(weights.values(), default=0)
    return sorted((v for v in found if v.size and weights[id(v)] * 20 >= biggest),
                  key=lambda v: v.size)


def _model_name(v: Variant) -> str:
    stem = _SHARD.sub("", v.files[0].rsplit("/", 1)[-1][:-5])
    return _QUANT.sub("", stem).lower()


def memory_needed(size: float) -> int:
    """An estimate for weights of this many bytes."""
    return round(size * 1.1 + 0.5 * GB)


def fits(need: int, ram: int | None, vram: int | None, offload: bool = False) -> str | None:
    """Where this many bytes fit: "gpu", "ram", "no", or None if we don't know the computer.

    With `offload`, also "split": what the GPU can't hold goes to normal memory.
    """
    if vram is not None and need <= vram * VRAM_SHARE:
        return "gpu"
    if offload and vram and ram and need <= vram * VRAM_SHARE + ram * RAM_SHARE:
        return "split"
    if ram is None:
        return None
    return "ram" if need <= ram * RAM_SHARE else "no"


def _bits(v: Variant) -> int | None:
    if not v.name:
        return None
    if v.name in _FULL:
        return 16
    digits = re.search(r"\d", v.name)
    return int(digits.group()) if digits else None


def _best(variants: list[Variant], ram: int | None, vram: int | None) -> Variant | None:
    if ram is None and vram is None:
        return None
    known = [v for v in variants if _bits(v)]
    gpu = [v for v in known if v.fits == "gpu" and (_bits(v) or 99) <= 8]
    usable = [v for v in known if v.fits in ("ram", "gpu", "split")]
    # Splitting is slower, so it only wins when the GPU alone would mean heavy compression.
    split = any(v.fits == "split" and (_bits(v) or 0) >= 4 for v in usable)
    if gpu and not (split and (_bits(gpu[-1]) or 0) < 4):
        return gpu[-1]
    standard = [v for v in usable if v.name in ("Q4_K_M", "UD-Q4_K_M")]
    small = [v for v in usable if (_bits(v) or 99) <= 4]
    return (standard or small[-1:] or usable[:1] or [None])[0]


def _commands(repo_id: str, v: Variant, runnable: bool) -> dict[str, str]:
    # File names are written by strangers and these lines get pasted into a shell.
    if not all(_SAFE.match(text) for text in (repo_id, *v.files)):
        return {}
    commands = {}
    if v.name and runnable:
        if len(v.files) == 1:
            commands["Ollama"] = f"ollama run hf.co/{repo_id}:{v.name}"
        commands["llama.cpp"] = f"llama-server -hf {repo_id}:{v.name}"
    commands["Just download"] = f"hf download {repo_id} {' '.join(v.files)}"
    return commands
