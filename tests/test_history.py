import io
from datetime import date, timedelta

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import ranged
from hf_stats_core import MissingExtra, NoHistory, Unavailable
from hf_stats_core.history import build_points, read_month

API = "modelpulse.ifsp.dev/api/model/acme/tiny"
FILES = "/datasets/modelpulse/model-pulse-data"
TODAY = date.today()


def day(ago: int) -> str:
    return (TODAY - timedelta(days=ago)).isoformat()


def parquet(rows: list[dict], group: int = 2) -> bytes:
    out = io.BytesIO()
    schema = pa.schema([("id", pa.string()), ("day", pa.date32()), ("dl30", pa.int32()),
                        ("dl_all", pa.int64()), ("likes", pa.int32())])
    pq.write_table(pa.Table.from_pylist(rows, schema), out, row_group_size=group)
    return out.getvalue()


def test_points_gaps_drops_and_unknowns():
    points = build_points([
        {"day": "2025-03-06", "dl_all": 90, "dl30": 1, "likes": 1},
        {"day": "2025-03-01", "dl_all": None, "dl30": 1, "likes": 1},
        {"day": "2025-03-02", "dl_all": 100, "dl30": 1, "likes": 1},
        {"day": "2025-03-05", "dl_all": 160, "dl30": 1, "likes": 1},
        {"day": "2025-03-07", "dl_all": 90, "dl30": 1, "likes": 1},
    ])
    assert [p.downloads for p in points] == [None, None, 60, None, 0]
    gap = points[2]
    assert (gap.span_days, gap.downloads_per_day, gap.estimated) == (3, 20.0, True)
    assert not points[4].estimated


def test_from_api(stats, hub):
    hub.routes[API] = {"series": {"day": [day(100), day(2), day(1)], "dl30": [1, 2, 3],
                                  "dl_all": [10, 20, 25], "likes": [5, 6, 4]}}
    h = stats.history("acme/tiny", days=30)
    assert h.source == "Model Pulse API" and [p.downloads for p in h.points] == [10, 5]
    assert h.points[0].estimated and h.downloads_gained == 5 and h.likes_gained == -2
    assert len(stats.history("acme/tiny", days=None).points) == 3


def test_untracked(stats, hub):
    hub.routes[API] = (404, {"detail": "not tracked"}, {})
    with pytest.raises(NoHistory):
        stats.history("acme/tiny")


@pytest.fixture
def files(hub):
    months: dict[str, list[dict]] = {}
    for ago in (3, 2, 1):
        when = TODAY - timedelta(days=ago)
        for name in ("aaa/first", "acme/tiny", "zzz/last"):
            months.setdefault(f"{when:%Y-%m}", []).append(
                {"id": name, "day": when, "dl30": 9, "dl_all": 100 - ago, "likes": 1})
    months.setdefault(f"{TODAY - timedelta(days=19):%Y-%m}", [])
    for month, rows in months.items():
        hub.routes[f"{FILES}/resolve/main/series/{month}.parquet"] = ranged(
            parquet(sorted(rows, key=lambda r: (r["id"], r["day"]))))
    hub.routes[f"{FILES}/raw/main/meta.json"] = {"skip_days": [day(2)]}


def test_falls_back_to_files_and_skips_bad_days(stats, hub, files):
    hub.routes[API] = httpx.ConnectError("down")
    h = stats.history("acme/tiny", days=5)
    assert "Hugging Face" in h.source and any("unavailable" in n for n in h.notes)
    assert [p.day.isoformat() for p in h.points] == [day(3), day(1)]
    assert h.points[1].downloads == 2 and h.points[1].estimated


def test_no_third_party_only_contacts_hugging_face(stats, hub, files):
    stats.history("acme/tiny", days=5, third_party=False)
    assert {r.url.host for r in hub.requests} == {"huggingface.co"}


def test_private_names_stay_private(stats, hub, monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    hub.routes["/api/models/acme/tiny"] = dict(hub.routes["/api/models/acme/tiny"], private=True)
    with pytest.raises(NoHistory, match="is private"):
        stats.history("acme/tiny")
    assert {r.url.host for r in hub.requests} == {"huggingface.co"}


def test_being_blocked_is_not_the_same_as_untracked(stats, hub, files):
    hub.routes[API] = (403, {}, {})
    assert "Hugging Face" in stats.history("acme/tiny", days=5).source


def test_a_missing_past_month_is_an_error(stats, hub, files):
    with pytest.raises(Unavailable, match="is missing"):
        stats.history("acme/tiny", days=200, third_party=False)


def test_without_the_optional_extra(stats, hub, monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    hub.routes[API] = httpx.ConnectError("down")
    with pytest.raises(MissingExtra, match=r'uvx "hf-stats\[files\]" history acme/tiny$'):
        stats.history("acme/tiny")
    with pytest.raises(MissingExtra, match=r"history acme/tiny --no-third-party$"):
        stats.history("acme/tiny", third_party=False)


def test_reader_downloads_only_what_it_needs(stats, hub):
    rows = [{"id": f"o/{i:06}", "day": date(2025, 3, 1), "dl30": i, "dl_all": i * 7919,
             "likes": i % 97} for i in range(60_000)]
    content = parquet(rows, group=5000)
    url = f"{FILES}/resolve/main/series/2025-03.parquet"
    received = []

    def serve(request):
        response = ranged(content)(request)
        received.append(len(response.content))
        return response

    hub.routes[url] = serve
    found = read_month(stats.client, f"https://huggingface.co{url}", "o/031234")
    assert found == [{"day": "2025-03-01", "dl30": 31234, "dl_all": 31234 * 7919, "likes": 0}]
    assert sum(received) < len(content) / 2 and len(received) <= 3
    assert read_month(stats.client, f"https://huggingface.co{url}", "zzz/none") == []


def test_corrupt_file_is_an_error_not_an_empty_history(stats, hub):
    url = f"{FILES}/resolve/main/series/2025-03.parquet"
    hub.routes[url] = ranged(b"not parquet at all" * 10)
    with pytest.raises(Unavailable):
        read_month(stats.client, f"https://huggingface.co{url}", "a/b")
