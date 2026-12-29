"""A static SVG badge. It shows the number on the day it was made; it does not update itself."""

from datetime import date
from xml.sax.saxutils import escape

from .errors import HFStatsError
from .formatting import compact, size
from .schemas import Badge, Overview

METRICS = ("downloads", "downloads-all", "likes", "params", "size")
_WIDE, _NARROW = set("mwMW%@"), set("iljtfrI.,:;'|! ")


def _width(text: str) -> int:
    """Close enough to Verdana 11px; textLength makes the renderer fit it exactly."""
    return round(sum(10 if c in _WIDE else 4.5 if c in _NARROW else 7 for c in text)) + 12


def make_badge(repo: Overview, metric: str = "downloads", label: str | None = None) -> Badge:
    values = {
        "downloads": ("downloads", repo.downloads_30d, lambda v: f"{compact(v)}/month"),
        "downloads-all": ("downloads", repo.downloads_all_time, compact),
        "likes": ("likes", repo.likes, compact),
        "params": ("params", repo.parameters and repo.parameters.total, compact),
        "size": ("size", repo.files and repo.files.current_size, size),
    }
    if metric not in values:
        raise HFStatsError(f"Unknown badge '{metric}'. Use one of: {', '.join(METRICS)}.")
    default, number, show = values[metric]
    if number is None:
        raise HFStatsError(f"No '{metric}' figure is available for this {repo.type}, "
                           "so there is nothing to put on a badge.")
    label, value, today = label or default, show(number), date.today()
    left, right = _width(label), _width(value)
    total = left + right
    title = escape(f"{label}: {value} ({repo.id}, {today})", {'"': "&quot;"})

    def text(content: str, x: float, width: int) -> str:
        attrs = f'textLength="{width - 10}" lengthAdjust="spacingAndGlyphs"'
        safe = escape(content)
        return (f'<text x="{x}" y="15" fill="#000" fill-opacity=".3" {attrs}>{safe}</text>'
                f'<text x="{x}" y="14" {attrs}>{safe}</text>')

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="20" role="img" '
        f'aria-label="{title}"><title>{title}</title>'
        f'<clipPath id="r"><rect width="{total}" height="20" rx="3"/></clipPath>'
        f'<g clip-path="url(#r)"><rect width="{left}" height="20" fill="#444"/>'
        f'<rect x="{left}" width="{right}" height="20" fill="#b45309"/></g>'
        f'<g fill="#fff" text-anchor="middle" font-family="Verdana,DejaVu Sans,sans-serif" '
        f'font-size="11">{text(label, left / 2, left)}{text(value, left + right / 2, right)}'
        f"</g></svg>\n")
    return Badge(label=label, value=value, as_of=today, svg=svg)
