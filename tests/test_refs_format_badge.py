import xml.etree.ElementTree as ET

import pytest

from hf_stats_core import HFStatsError, InvalidRef
from hf_stats_core.formatting import compact, size
from hf_stats_core.refs import parse_ref, parse_username


@pytest.mark.parametrize(("text", "expected"), [
    ("acme/tiny", ("acme/tiny", None)),
    ("gpt2", ("gpt2", None)),
    (" datasets/acme/data ", ("acme/data", "dataset")),
    ("spaces/acme/demo", ("acme/demo", "space")),
    ("https://huggingface.co/acme/tiny", ("acme/tiny", "model")),
    ("https://huggingface.co/gpt2/tree/main", ("gpt2", "model")),
    ("https://huggingface.co/datasets/acme/data/blob/main/a/b.csv?x=1#y", ("acme/data", "dataset")),
    ("hf.co/spaces/acme/demo", ("acme/demo", "space")),
])
def test_parses_ids_and_links(text, expected):
    ref = parse_ref(text)
    assert (ref.id, ref.type) == expected


@pytest.mark.parametrize("text", [
    "", "/", "a/b/c", "../etc", "a/..", "https://example.com/a/b", "https://huggingface.co/",
    "https://huggingface.co/docs/hub", "https://huggingface.co.evil.com/a/b", "a b/c", "a/b?x=1",
])
def test_rejects_everything_else(text):
    with pytest.raises(InvalidRef):
        parse_ref(text)


def test_type_conflict():
    assert parse_ref("acme/x", "space").type == "space"
    with pytest.raises(InvalidRef):
        parse_ref("datasets/acme/x", "model")


def test_username():
    assert parse_username("@ann") == parse_username("https://huggingface.co/ann") == "ann"
    with pytest.raises(InvalidRef):
        parse_username("ann/../bob")


@pytest.mark.parametrize(("value", "text"), [
    (0, "0"), (999, "999"), (1000, "1K"), (1234, "1.23K"), (999_999, "1M"),
    (3_560_313, "3.56M"), (100_000, "100K"), (1_020_000_000, "1.02B"), (-1500, "-1.5K"),
])
def test_compact(value, text):
    assert compact(value) == text


def test_size():
    assert [size(n) for n in (0, 999, 999_604_126, 54_812_538_723_397)] == [
        "0 B", "999 B", "1.00 GB", "54.8 TB"]


def test_badge_is_valid_escaped_svg(stats):
    badge = stats.badge("acme/tiny", label="<a> & \"b\"")
    assert badge.value == "1.23K/month"
    root = ET.fromstring(badge.svg)
    assert "acme/tiny" in root.attrib["aria-label"]


def test_badge_refuses_to_invent_a_number(stats):
    with pytest.raises(HFStatsError, match="nothing to put on a badge"):
        stats.badge("spaces/acme/demo")
