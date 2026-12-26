"""Whether a failed coding-agent session was refused by the account's own
usage limit, read from the events of that one invocation. A pure function:
it launches nothing, records nothing and parses no JSON. The caller hands
it events it has already parsed, so classification adds no way for a
session to fail.

Claude Code types the refusal, so only typed fields are read: an
`api_error` of `usage_limit_reached` with the refused request's
`rate_limit_info`, or a last `rate_limit_event` whose status is
`rejected` and that paid usage does not cover. Codex's `exec --json`
carries no typed kind, so its `error` / `turn.failed` message is matched.

A session that exited cleanly is never limited, and neither is one with
nothing recognisable in it. The CLIs' output is not a stable contract, so
an unexpected field type reads as absent."""

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from kapso.execution.coding_agents.transcripts import (
    CLAUDE_HOST,
    CODEX_HOST,
    HOSTS,
)

CLAUDE_LIMIT_ERROR = "usage_limit_reached"
# The overage statuses under which paid extra usage carries a rejected
# plan window, so requests are still served.
COVERING_OVERAGE = ("allowed", "allowed_warning")
# Epoch seconds past this are not a time (milliseconds, or garbage).
MAX_EPOCH_SECONDS = 1e11
# Codex writes a typographic apostrophe.
CODEX_LIMIT_TEXT = re.compile(r"You[’']ve hit your usage limit")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
# "try again at 3:05 PM" the same day, "Try again at Jan 2nd, 2027 3:05 PM"
# otherwise; both in the machine's local time.
CODEX_RESET_TEXT = re.compile(
    r"[Tt]ry again at "
    rf"(?:(?P<month>{'|'.join(MONTHS)}) "
    r"(?P<day>\d{1,2})(?:st|nd|rd|th), "
    r"(?P<year>[1-9]\d{3}) )?"
    r"(?P<hour>1[0-2]|[1-9]):(?P<minute>[0-5]\d) (?P<half>AM|PM)"
)


@dataclass(frozen=True)
class UsageLimit:
    """One invocation's answer. `limit_type` is the host's own name for the
    window (`five_hour`, `seven_day`, ...) and `resets_at` an aware time;
    each is None when the host did not say."""

    limited: bool
    host: str
    limit_type: Optional[str] = None
    resets_at: Optional[datetime] = None


def classify_usage_limit(
    host: str,
    events: Iterable[dict],
    returncode: Optional[int],
    now: datetime,
) -> UsageLimit:
    """Classify one invocation. `returncode` is None for a process that was
    killed before it was reaped; `now` is the local time, which dates a
    Codex reset given as a clock time alone."""
    if host == CLAUDE_HOST:
        return _classify_claude(events, returncode)
    if host == CODEX_HOST:
        return _classify_codex(events, returncode, now)
    raise ValueError(
        f"no usage-limit classifier for host {host!r}; "
        f"the hosts are {', '.join(HOSTS)}"
    )


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _classify_claude(
    events: Iterable[dict],
    returncode: Optional[int],
) -> UsageLimit:
    refusal = None  # the typed error's rate_limit_info
    latest = {}  # the last rate_limit_event's
    failed = returncode != 0
    for event in events:
        kind = event.get("type")
        if kind == "rate_limit_event":
            latest = _mapping(event.get("rate_limit_info"))
        elif kind == "result" and event.get("is_error"):
            failed = True
        if event.get("api_error") == CLAUDE_LIMIT_ERROR:
            params = _mapping(event.get("api_error_params"))
            refusal = _mapping(params.get("rate_limit_info"))
    rejected = (
        latest.get("status") == "rejected"
        and latest.get("overageStatus") not in COVERING_OVERAGE
    )
    if not failed or (refusal is None and not rejected):
        return UsageLimit(limited=False, host=CLAUDE_HOST)
    # The refusal's own record first; an event fills what it left out.
    info = {**(latest if rejected else {}), **(refusal or {})}
    limit_type = info.get("rateLimitType")
    return UsageLimit(
        limited=True,
        host=CLAUDE_HOST,
        limit_type=limit_type if isinstance(limit_type, str) else None,
        resets_at=_from_epoch(info.get("resetsAt")),
    )


def _from_epoch(seconds: Any) -> Optional[datetime]:
    if not isinstance(seconds, (int, float)):
        return None
    if not 0 < seconds < MAX_EPOCH_SECONDS:
        return None
    return datetime.fromtimestamp(seconds, timezone.utc)


def _classify_codex(
    events: Iterable[dict],
    returncode: Optional[int],
    now: datetime,
) -> UsageLimit:
    if returncode != 0:
        for event in events:
            message = _codex_error_message(event)
            if CODEX_LIMIT_TEXT.search(message):
                return UsageLimit(
                    limited=True,
                    host=CODEX_HOST,
                    resets_at=_codex_reset(message, now),
                )
    return UsageLimit(limited=False, host=CODEX_HOST)


def _codex_error_message(event: dict) -> str:
    """The text of a failed turn's events only: an agent's own messages may
    quote a limit it never hit."""
    if event.get("type") == "error":
        message = event.get("message")
    elif event.get("type") == "turn.failed":
        message = _mapping(event.get("error")).get("message")
    else:
        message = None
    return message if isinstance(message, str) else ""


def _codex_reset(message: str, now: datetime) -> Optional[datetime]:
    found = CODEX_RESET_TEXT.search(message)
    if found is None:
        return None
    year, month, day = now.year, now.month, now.day
    if found["month"]:
        year, day = int(found["year"]), int(found["day"])
        month = MONTHS.index(found["month"]) + 1
        if not 1 <= day <= calendar.monthrange(year, month)[1]:
            return None
    hour = int(found["hour"]) % 12 + (12 if found["half"] == "PM" else 0)
    minute = int(found["minute"])
    return datetime(year, month, day, hour, minute).astimezone()
