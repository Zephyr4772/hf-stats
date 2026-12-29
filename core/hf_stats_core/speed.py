"""How fast a chat model might answer, in tokens per second. Rough by nature.

Writing one token means reading every active weight once, so memory speed sets the pace.
The constants fit llama.cpp's public GPU tables and the community results collected by llmfit.
"""

import re

GB = 10**9
_USED = 0.7  # share of a GPU's memory speed that real apps reach
_FIXED, _FIXED_EXPERTS = 0.001, 0.0025  # seconds per token that don't depend on size
# What ordinary computers reach without a GPU, in GB per second. Most measured ones fall inside.
_RAM, _RAM_EXPERTS = (8, 50), (4, 20)

# GB per second. Laptop chips share a name with faster desktop cards, so they are listed apart.
_LAPTOP = {"4090": 576, "4080": 432, "4070": 256, "4060": 256, "4050": 192, "3070": 448,
           "3060": 336}
_DESKTOP = {"5090": 1792, "5080": 960, "5070 ti": 896, "5070": 672, "5060 ti": 448, "5060": 448,
            "4090": 1008, "4080 super": 736, "4080": 717, "4070 ti super": 672, "4070": 504,
            "4060 ti": 288, "4060": 272, "3090 ti": 1008, "3090": 936, "3080 ti": 912,
            "3080": 760, "3070 ti": 608, "3070": 448, "3060 ti": 448, "3060": 360,
            "2080 ti": 616, "2080 super": 496, "2080": 448, "2070": 448, "2060 super": 448,
            "2060": 336, "1660 ti": 288, "1660 super": 336, "1660": 192, "1650 super": 192,
            "1650": 128}
# Some chips come in two speeds; these are the slower ones.
_APPLE = {"m1 ultra": 800, "m1 max": 400, "m1 pro": 200, "m1": 68, "m2 ultra": 800, "m2 max": 400,
          "m2 pro": 200, "m2": 100, "m3 ultra": 800, "m3 max": 300, "m3 pro": 150, "m3": 100,
          "m4 max": 410, "m4 pro": 273, "m4": 120, "m5 max": 460, "m5 pro": 307, "m5": 154}
_ACTIVE = {"openai/gpt-oss-20b": 3.6, "openai/gpt-oss-120b": 5.1}


def bandwidth(gpu: str | None) -> int | None:
    """Memory speed of a GPU by name, or None if we don't know it."""
    name = re.sub(r"\s+", " ", (gpu or "").lower())
    if name.startswith("apple "):
        return _APPLE.get(name.removeprefix("apple "))
    found = re.search(r"\b(?:rtx|gtx) (\d{4}(?: ti)?(?: super)?)\b(.*)", name)
    if not found:
        return None
    if re.search(r"laptop|mobile|max-q", found.group(2)):
        return _LAPTOP.get(found.group(1))
    model = found.group(1)
    return _DESKTOP.get(model) or _DESKTOP.get(re.sub(r" (super|ti)$", "", model))


def active_billions(repo_id: str) -> float | None:
    """Names like 26B-A4B say that only 4B parameters work on each token."""
    found = re.search(r"-A(\d+(?:\.\d+)?)B", repo_id)
    return float(found.group(1)) if found else _ACTIVE.get(repo_id)


def tokens_per_second(active: float, experts: bool, where: str, on_gpu: float,
                      gpu: str | None) -> tuple[float, float] | None:
    """Slowest and fastest guess for `active` bytes read per token, equal when it's one figure.

    `on_gpu` is the share of the model that the GPU holds.
    """
    size = active / GB
    slow, fast = _RAM_EXPERTS if experts else _RAM
    if where == "ram":
        return slow / size, fast / size
    speed = bandwidth(gpu)
    if not speed:
        return None
    gpu_time = size * on_gpu / (speed * _USED) + (_FIXED_EXPERTS if experts else _FIXED)
    if where == "gpu":
        return 1 / gpu_time, 1 / gpu_time
    rest = size * (1 - on_gpu)
    return 1 / (gpu_time + rest / slow), 1 / (gpu_time + rest / fast)
