"""Daily history from the Model Pulse open dataset. The Hub itself only publishes today's counts."""

import importlib.util
import io
import struct
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from urllib.parse import quote

import httpx

from .client import HISTORY_REPO, HUB, HubClient
from .errors import HFStatsError, MissingExtra, NoHistory, NotFound, Unavailable
from .schemas import History, HistoryPoint, Milestone, Trend

API = "https://modelpulse.ifsp.dev/api"
DATASET_URL = f"{HUB}/datasets/{HISTORY_REPO}"
FIRST_DAY = date(2024, 7, 29)
_FILES = f"{DATASET_URL}/resolve/main"
_FOLDER = {"model": "series", "dataset": "datasets/series", "space": "spaces/series"}
_HOUR = 3600
Row = dict  # day (ISO string), dl30, dl_all, likes


def fetch_history(client: HubClient, repo_type: str, repo_id: str, days: int | None = 90,
                  third_party: bool = True) -> History:
    """`days=None` means everything. `third_party=False` only talks to huggingface.co."""
    notes: list[str] = []
    rows: list[Row] | None = None
    if third_party:
        try:
            data = client.json(f"{API}/{repo_type}/{quote(repo_id)}", ttl=_HOUR, retries=1)
            series = data["series"]
            rows = [dict(zip(series, values, strict=True)) for values in zip(*series.values(),
                                                                            strict=True)]
            source, url = "Model Pulse API", f"https://modelpulse.ifsp.dev/{repo_type}/{repo_id}"
        except NotFound as e:
            raise _untracked(repo_id) from e
        except (HFStatsError, KeyError, TypeError, ValueError, AttributeError):
            rows = None
            notes.append("The Model Pulse API was unavailable, so this was read from its "
                         "dataset files instead.")
    if rows is None:
        if importlib.util.find_spec("pyarrow") is None:
            raise MissingExtra(
                ("The Model Pulse API is unavailable. " if third_party else "")
                + "Reading history straight from Hugging Face needs an optional download of "
                "30-60 MB. Run it with: uvx \"hf-stats[files]\" history " + repo_id
                + (f" --type {repo_type}" if repo_type != "model" else "")
                + ("" if third_party else " --no-third-party"))
        rows = _from_files(client, repo_type, repo_id, days)
        source, url = "Model Pulse dataset on Hugging Face", DATASET_URL
    if not rows:
        raise _untracked(repo_id)
    everything = points = build_points(rows)
    if days is not None:
        cutoff = points[-1].day - timedelta(days=days)
        points = [p for p in points if p.day >= cutoff]
    if (date.today() - points[-1].day).days > 3:
        notes.append(f"The newest snapshot is from {points[-1].day}.")
    if repo_type == "space":
        notes.append("Spaces have likes only: the Hub does not publish visits or downloads.")
    elif any(p.downloads is None for p in points[1:]):
        notes.append("Some days have no daily downloads: all-time counts start on 2025-02-27, "
                     "and the Hub's counters occasionally go down.")
    if any(p.estimated for p in points[1:]):
        notes.append("Some days have no usable snapshot. Downloads across those gaps are shown "
                     "as a daily average and marked as estimates.")
    return History(id=repo_id, type=repo_type, source=source, source_url=url, points=points,
                   downloads_gained=_gained([p.downloads_all_time for p in points]),
                   likes_gained=_gained([p.likes for p in points]),
                   trend=trend(everything), milestones=milestones(everything), notes=notes)


def _untracked(repo_id: str) -> NoHistory:
    return NoHistory(f"No history for '{repo_id}'. Model Pulse tracks models and datasets once "
                     "they have about 10 downloads a month or a like, and Spaces once they have "
                     "a like.")


def build_points(rows: list[Row]) -> list[HistoryPoint]:
    points: list[HistoryPoint] = []
    for row in sorted(rows, key=lambda r: str(r["day"])):
        point = HistoryPoint(day=row["day"], downloads_30d=row.get("dl30"),
                             downloads_all_time=row.get("dl_all"), likes=row.get("likes"))
        if points:
            previous = points[-1]
            point.span_days = (point.day - previous.day).days
            if not point.span_days:
                continue
            now, before = point.downloads_all_time, previous.downloads_all_time
            if now is not None and before is not None and now >= before:
                point.downloads = now - before
                point.downloads_per_day = round(point.downloads / point.span_days, 1)
                point.estimated = point.span_days > 1
        points.append(point)
    return points


def trend(points: list[HistoryPoint]) -> Trend | None:
    """Rates over the days actually covered, so a missing snapshot can't skew them."""
    known = [p for p in points if p.downloads_all_time is not None]
    if not known:
        return None

    def near(day: date) -> HistoryPoint | None:
        close = [p for p in known if abs((p.day - day).days) <= 3]
        return min(close, key=lambda p: abs((p.day - day).days), default=None)

    end = known[-1]
    middle, start = near(end.day - timedelta(days=30)), near(end.day - timedelta(days=60))
    if middle is None or start is None:
        return None
    recent = (end.downloads_all_time - middle.downloads_all_time) / (end.day - middle.day).days
    before = (middle.downloads_all_time - start.downloads_all_time) / (middle.day - start.day).days
    if recent < 0 or before < 0:
        return None  # the Hub corrected its counter somewhere in here
    return Trend(recent_per_day=round(recent, 1), previous_per_day=round(before, 1),
                 change=round(recent / before - 1, 4) if before else None)


def milestones(points: list[HistoryPoint]) -> list[Milestone]:
    """Powers of ten we saw a repo pass. Ones passed before the data starts are unknown."""
    known = [p for p in points if p.downloads_all_time is not None]
    found, reached = [], known[0].downloads_all_time if known else 0
    for p in known[1:]:
        for power in range(3, 13):
            if reached < 10**power <= p.downloads_all_time:
                found.append(Milestone(downloads=10**power, day=p.day))
        reached = max(reached, p.downloads_all_time)
    return found


def _gained(values: list[int | None]) -> int | None:
    """Change over the whole window, or None if either end is unknown."""
    if len(values) < 2 or values[0] is None or values[-1] is None:
        return None
    return values[-1] - values[0]


# --- Reading the dataset files directly -------------------------------------------------------
# One Parquet file per month, sorted by repo id, so the footer plus one row group is enough.

def _from_files(client: HubClient, repo_type: str, repo_id: str, days: int | None) -> list[Row]:
    today = date.today()
    # Extra days so the first point shown still has a predecessor, even after a gap or a lag.
    start = FIRST_DAY if days is None else max(FIRST_DAY, today - timedelta(days=days + 14))
    months = []
    cursor = start.replace(day=1)
    while cursor <= today:
        months.append(cursor.strftime("%Y-%m"))
        cursor = (cursor + timedelta(days=32)).replace(day=1)
    current = today.strftime("%Y-%m")
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(
            lambda m: _month(client, _FOLDER[repo_type], m, repo_id, m == current), months))
    rows = [row for result in results for row in result]
    skip: set[str] = set()
    if repo_type != "space":  # days when the Hub's download counters misbehaved
        name = "meta.json" if repo_type == "model" else "repos_meta.json"
        meta = client.json(f"{DATASET_URL}/raw/main/{name}", ttl=6 * _HOUR)
        skip = set(meta.get("skip_days") or [])
    return [r for r in rows if r["day"] not in skip]


def _month(client: HubClient, folder: str, month: str, repo_id: str, current: bool) -> list[Row]:
    key = f"history {folder} {month} {repo_id}"
    cached = client.cache.get(key, 6 * _HOUR if current else 7 * 24 * _HOUR)
    if cached is not None:
        return cached
    try:
        rows = read_month(client, f"{_FILES}/{folder}/{month}.parquet", repo_id)
    except NotFound as e:
        if current:
            return []  # on the first of the month the new file may not exist yet
        raise Unavailable(f"The history file for {month} is missing.") from e
    client.cache.set(key, rows)
    return rows


def read_month(client: HubClient, url: str, repo_id: str) -> list[Row]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    try:
        file = _RangeFile(client, url)
        parquet = pq.ParquetFile(file, pre_buffer=False)
        meta = parquet.metadata
        id_column = meta.schema.names.index("id")
        groups = []
        for i in range(meta.num_row_groups):
            stats = meta.row_group(i).column(id_column).statistics
            if stats is None or not stats.has_min_max or stats.min <= repo_id <= stats.max:
                groups.append(i)
        if not groups:
            return []
        for i in groups:
            file.preload(*_extent(meta.row_group(i)))
        table = parquet.read_row_groups(groups)
        rows = table.filter(pc.equal(table["id"], repo_id)).to_pylist()
    except (pa.ArrowException, OSError, struct.error, ValueError) as e:
        raise Unavailable(f"Could not read the history file {url.rsplit('/', 1)[-1]}.") from e
    return [{"day": r["day"].isoformat(), "dl30": r.get("dl30"), "dl_all": r.get("dl_all"),
             "likes": r.get("likes")} for r in rows]


def _extent(group) -> tuple[int, int]:
    columns = [group.column(i) for i in range(group.num_columns)]
    starts = [min(o for o in (c.dictionary_page_offset, c.data_page_offset) if o)
              for c in columns]
    ends = [s + c.total_compressed_size for s, c in zip(starts, columns, strict=True)]
    return min(starts), max(ends) - min(starts)


class _RangeFile(io.RawIOBase):
    """A read-only remote file that downloads only the byte ranges it is asked for."""

    def __init__(self, client: HubClient, url: str, tail: int = 65536):
        self._client, self._url, self._pos = client, url, 0
        self._blocks: list[tuple[int, bytes]] = []
        res = self._get(f"bytes=-{tail}")
        self.size = int(res.headers["content-range"].rsplit("/", 1)[1])
        self._blocks.append((self.size - len(res.content), res.content))
        footer = struct.unpack("<I", res.content[-8:-4])[0] + 8
        if footer > len(res.content):
            self.preload(self.size - footer, footer)

    def _get(self, byte_range: str) -> httpx.Response:
        # Compression would make the ranges meaningless.
        res = self._client.request(self._url, headers={"Range": byte_range,
                                                       "Accept-Encoding": "identity"})
        if res.status_code != 206:
            raise OSError("The server ignored the byte range.")
        return res

    def preload(self, start: int, length: int) -> None:
        if length > 0 and self._find(start, length) is None:
            res = self._get(f"bytes={start}-{start + length - 1}")
            self._blocks.append((start, res.content))

    def _find(self, start: int, length: int) -> bytes | None:
        for offset, data in self._blocks:
            if offset <= start and start + length <= offset + len(data):
                return data[start - offset:start - offset + length]
        return None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset + (0, self._pos, self.size)[whence]
        return self._pos

    def read(self, size: int = -1) -> bytes:
        left = max(self.size - self._pos, 0)
        size = left if size is None or size < 0 else min(size, left)
        if not size:
            return b""
        self.preload(self._pos, size)
        data = self._find(self._pos, size) or b""
        self._pos += len(data)
        return data
