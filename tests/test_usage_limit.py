"""The usage-limit classifier over both CLIs' events.

The fixtures are RECONSTRUCTED from the shipped binaries (Claude Code
2.1.358's SDK schema text, codex-cli 0.155.1's message templates), not
captured from a real limited account. They pin what the classifier reads,
not what the CLIs are proven to print."""

from datetime import datetime, timezone

import pytest

from kapso.execution.coding_agents.usage_limit import (
    UsageLimit,
    classify_usage_limit,
)

NOW = datetime(2026, 12, 26, 9, 0)
LIMIT = "You’ve hit your usage limit. "
RESET = 1798300800
RESET_TIME = datetime.fromtimestamp(RESET, timezone.utc)
GENERIC_429 = {
    "type": "result",
    "is_error": True,
    "result": 'API Error: 429 {"type":"rate_limit_error"}',
}


def limit_event(status="rejected", **info):
    return {
        "type": "rate_limit_event",
        "rate_limit_info": {
            "status": status,
            "rateLimitType": "five_hour",
            "resetsAt": RESET,
            **info,
        },
    }


def refusal(**info):
    return {
        "type": "assistant",
        "message": {"content": []},
        "error": "rate_limit",
        "is_api_error_message": True,
        "api_error": "usage_limit_reached",
        "api_error_params": {
            "rate_limit_info": {"status": "rejected", **info},
        },
    }


def claude(*events, returncode=1):
    return classify_usage_limit("claude_code", events, returncode, NOW)


def codex(*events, returncode=1):
    return classify_usage_limit("codex", events, returncode, NOW)


def codex_failure(message):
    return [
        {"type": "error", "message": message},
        {"type": "turn.failed", "error": {"message": message}},
    ]


def test_claude_typed_refusal_names_its_window_and_reset():
    typed = refusal(rateLimitType="seven_day", resetsAt=RESET)
    found = claude(typed, GENERIC_429)
    assert found == UsageLimit(True, "claude_code", "seven_day", RESET_TIME)


def test_claude_rejected_event_alone_is_a_limit():
    found = claude(limit_event(), GENERIC_429)
    assert found == UsageLimit(True, "claude_code", "five_hour", RESET_TIME)


def test_claude_refusal_record_wins_over_an_earlier_event():
    typed = refusal(rateLimitType="seven_day_opus")
    found = claude(limit_event(), typed, GENERIC_429)
    assert found.limit_type == "seven_day_opus"
    assert found.resets_at == RESET_TIME


def test_claude_unknown_reset_is_still_a_limit():
    """The S5 shim's reconstruction sends resetsAt 0."""
    found = claude(limit_event(resetsAt=0), GENERIC_429)
    assert found.limited and found.resets_at is None


@pytest.mark.parametrize(
    "events",
    [
        [GENERIC_429],
        [limit_event("allowed_warning"), GENERIC_429],
        [limit_event(), limit_event("allowed"), GENERIC_429],
        [limit_event(overageStatus="allowed"), GENERIC_429],
    ],
)
def test_claude_throttles_and_covered_windows_are_not_limits(events):
    assert claude(*events) == UsageLimit(False, "claude_code")


def test_claude_session_that_succeeded_is_not_limited():
    success = {"type": "result", "is_error": False, "result": "done"}
    assert not claude(limit_event(), success, returncode=0).limited


def test_codex_limit_with_a_dated_reset():
    message = LIMIT + "Try again at Jan 2nd, 2027 3:05 PM."
    reset = datetime(2027, 1, 2, 15, 5).astimezone()
    found = codex(*codex_failure(message))
    assert found == UsageLimit(True, "codex", None, reset)


def test_codex_same_day_reset_after_an_upsell():
    message = (
        "You’ve hit your usage limit. Upgrade to Plus to continue using "
        "Codex (https://chatgpt.com/explore/plus), or try again at 12:30 AM."
    )
    reset = datetime(2026, 12, 26, 0, 30).astimezone()
    assert codex(*codex_failure(message)).resets_at == reset


@pytest.mark.parametrize(
    "message",
    [
        "You’ve hit your usage limit. Try again later.",
        "You've hit your usage limit for gpt-5. Switch to another model "
        "now, or try again at Feb 30th, 2027 3:05 PM.",
    ],
)
def test_codex_limit_without_a_readable_reset(message):
    found = codex(*codex_failure(message))
    assert found.limited and found.resets_at is None


def test_codex_needs_a_failed_exit_and_an_error_event():
    text = "You’ve hit your usage limit. Try again later."
    quoted = {
        "type": "item.completed",
        "item": {"type": "agent_message", "text": text},
    }
    throttle = "exceeded retry limit, last status: 429 Too Many Requests"
    assert not codex(*codex_failure(text), returncode=0).limited
    assert not codex(quoted).limited
    assert not codex(*codex_failure(throttle)).limited


@pytest.mark.parametrize("host", ["claude_code", "codex"])
def test_no_events_is_not_limited(host):
    assert classify_usage_limit(host, [], 1, NOW) == UsageLimit(False, host)


def test_an_unknown_host_raises():
    with pytest.raises(ValueError, match="gemini"):
        classify_usage_limit("gemini", [], 1, NOW)
