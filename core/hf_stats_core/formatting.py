"""Short, honest number formatting, shared by badges and front ends."""


def compact(value: float) -> str:
    """1234567 -> 1.23M"""
    amount = float(value)
    for unit in ("", "K", "M", "B", "T"):
        digits = 0 if not unit else 2 if abs(amount) < 10 else 1 if abs(amount) < 100 else 0
        if abs(round(amount, digits)) < 1000 or unit == "T":
            if not unit:
                return f"{value:,.0f}"
            text = f"{amount:.{digits}f}"
            return (text.rstrip("0").rstrip(".") if "." in text else text) + unit
        amount /= 1000
    raise AssertionError("unreachable")


def size(value: float) -> str:
    """Bytes in decimal units, the way the Hub shows them."""
    amount = float(value)
    for unit in ("B", "kB", "MB", "GB", "TB", "PB"):
        digits = 0 if unit == "B" else 2 if amount < 10 else 1 if amount < 100 else 0
        if round(amount, digits) < 1000 or unit == "PB":
            return f"{amount:.{digits}f} {unit}"
        amount /= 1000
    raise AssertionError("unreachable")
