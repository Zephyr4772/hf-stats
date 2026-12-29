"""How much memory this computer has. Only for front ends that run on the user's own machine."""

import ctypes
import os
import platform
import subprocess
import sys

GIB = 2**30
RAM_SHARE, VRAM_SHARE = 0.75, 0.95  # how much a model may use, leaving some for everything else


def ram() -> int | None:
    """Installed memory in bytes, or None if the system won't say."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            *((name, ctypes.c_ulonglong) for name in (
                                "total", "free", "page_total", "page_free", "virtual_total",
                                "virtual_free", "extended"))]
            status = Status(length=ctypes.sizeof(Status))
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.total) if ok else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def gpu() -> tuple[str, int] | None:
    """Name and memory in bytes of the largest NVIDIA GPU. None means we couldn't see one."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [line.split(",", 1) for line in done.stdout.splitlines()]
    found = [(int(row[0]) * 2**20, row[1].strip()) for row in rows
             if len(row) == 2 and row[0].strip().isdigit()]
    if done.returncode or not found:
        return None
    memory, name = max(found)
    return name, memory


def vram() -> int | None:
    """Memory of the largest NVIDIA GPU in bytes. None means we couldn't see one."""
    found = gpu()
    return found[1] if found else None


def apple_chip() -> str | None:
    """Such as "Apple M4 Pro"."""
    try:
        done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, timeout=5, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def shares_memory() -> bool:
    """Apple Silicon has one pool of memory for the processor and the GPU."""
    return sys.platform == "darwin" and platform.machine() == "arm64"
