"""Errors core raises. Each has a stable `code`, used in --json output and by the API."""


class HFStatsError(Exception):
    code = "error"


class InvalidRef(HFStatsError):
    code = "invalid_ref"


class NotFound(HFStatsError):
    """The Hub answers the same way for missing and private repos, so we can't tell them apart."""

    code = "not_found_or_private"


class Gated(HFStatsError):
    code = "gated"


class RateLimited(HFStatsError):
    code = "rate_limited"

    def __init__(self, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class Unavailable(HFStatsError):
    """Network failure, timeout, or a server error."""

    code = "unavailable"


class NoHistory(HFStatsError):
    code = "no_history"


class MissingExtra(HFStatsError):
    code = "missing_extra"
