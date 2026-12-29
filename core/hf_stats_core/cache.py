"""A small JSON-on-disk cache. A broken or read-only cache never breaks a command."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from platformdirs import user_cache_dir

_KEEP_DAYS = 30


class Cache:
    def __init__(self, directory: Path | str | None = None, enabled: bool = True):
        self.dir = Path(directory or os.environ.get("HF_STATS_CACHE")
                        or user_cache_dir("hf-stats", appauthor=False))
        self.enabled = enabled

    def _path(self, key: str) -> Path:
        return self.dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def get(self, key: str, ttl: float) -> Any | None:
        if not self.enabled:
            return None
        try:
            entry = json.loads(self._path(key).read_text(encoding="utf-8"))
            if 0 <= time.time() - entry["at"] < ttl:
                return entry["value"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        tmp = None
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"at": time.time(), "value": value}, f)
            os.replace(tmp, self._path(key))
        except OSError:
            if tmp:
                Path(tmp).unlink(missing_ok=True)

    def prune(self) -> None:
        """Drop entries nobody has refreshed in a month. Only touches our own file names."""
        cutoff = time.time() - _KEEP_DAYS * 86400
        try:
            for path in self.dir.glob("*.json"):
                if len(path.stem) == 64 and path.stat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
        except OSError:
            pass
