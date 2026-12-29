"""How much memory a conversation takes, worked out from the shape of a chat model's layers."""

import re
from concurrent.futures import ThreadPoolExecutor

from .client import HubClient
from .errors import HFStatsError, RateLimited

CONTEXT = 8192  # tokens to leave room for unless told otherwise
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn|attention|attn)\."
                    r"(k_proj|v_proj|qkv_proj|query_key_value)\.weight$")
_NOT_TEXT = re.compile(r"visual|vision|audio|(?:^|\.)(?:mtp|draft)", re.IGNORECASE)
_BYTES = 2  # llama.cpp and Ollama store the conversation in 16-bit by default
# Models that only keep recent text in most layers: how many tokens, and every how many layers
# one keeps everything. From each architecture's defaults in the Transformers library.
_RECENT = {"gemma2": (4096, 2), "gemma3": (1024, 6), "gemma3_text": (1024, 6),
           "gemma3n": (512, 5), "gemma4": (1024, 6), "gpt_oss": (128, 2), "cohere2": (4096, 4),
           "olmo3": (4096, 4)}
_EVERYTHING = {"llama", "mistral", "qwen2", "qwen2_vl", "qwen2_5_vl", "qwen3", "qwen3_moe",
               "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "phi3"}
_BATCH = 512  # llama.cpp keeps this many more tokens than the model looks back at


class Shape:
    """The parts of a model's structure that decide its memory and speed."""

    def __init__(self, layers: dict[int, int], experts: bool, tags: list[str]):
        self.layers = layers  # bytes each layer keeps per token
        self.experts = experts  # whether only part of the model works on each token
        self.recent = next((_RECENT[t] for t in tags if t in _RECENT), None)
        self.sure = self.recent is not None or any(t in _EVERYTHING for t in tags)

    def memory(self, tokens: int) -> int:
        """Bytes for a conversation this long. The most it could be, unless `sure`."""
        if not self.recent:
            return sum(self.layers.values()) * tokens
        window, every = self.recent
        return sum(per_token * (tokens if (layer + 1) % every == 0
                                else min(tokens, window + _BATCH))
                   for layer, per_token in self.layers.items())


def read_shape(client: HubClient, raw: dict, pool: ThreadPoolExecutor) -> Shape | None:
    """None if we can't open the files, or they aren't laid out in a way we understand."""
    try:
        return _read_shape(client, raw, pool)
    except RateLimited:
        raise
    except HFStatsError:  # such as a repo that needs a login
        return None


def _read_shape(client: HubClient, raw: dict, pool: ThreadPoolExecutor) -> Shape | None:
    entries, complete = client.pages(f"/api/models/{raw['id']}/tree/main", {"limit": 1000},
                                     max_pages=2, ttl=86400)
    paths = [e["path"] for e in entries if client.has_free_header(raw, e.get("path", ""))]
    if not paths or not complete:
        return None
    sizes: dict[str, list[int]] = {}
    for header in pool.map(lambda path: client.header(raw, path), paths):
        sizes |= header
    parts: dict[int, dict[str, int]] = {}
    for name, shape in sizes.items():
        found = _LAYER.search(name)
        if not found or _NOT_TEXT.search(name):
            continue
        if len(shape) != 2:
            return None  # compressed in a way that hides the real shape
        layer, part = int(found.group(1)), found.group(2)
        # Fused layers hold the query too, which is as wide as the input.
        width = shape[0] if part in ("k_proj", "v_proj") else shape[0] - shape[1]
        parts.setdefault(layer, {})[part] = width
    for p in parts.values():
        if "k_proj" in p:
            p.setdefault("v_proj", p["k_proj"])  # Gemma 4 uses one for both
        if set(p) == {"v_proj"} or min(p.values()) <= 0:
            return None
    if not parts:
        return None
    return Shape({layer: sum(p.values()) * _BYTES for layer, p in parts.items()},
                 any(re.search(r"\bexperts\b", name) for name in sizes), raw.get("tags") or [])
