"""Codex CLI ideation runner for the generic strategy's ensemble ideation.

Deliberately NOT a full CodingAgent adapter: ideation is a text-out task,
so this shells out one non-interactive `codex exec` in the materialized
parent worktree. Its `workspace-write` sandbox writes that temporary
worktree and `/tmp`, for the scratch files an idea is tested with, and
nothing else. Codex brings its own read tools and web search (--search);
the caller mounts the gates of a session that has any.

Env hygiene: the subprocess never sees OPENAI_API_KEY. On PostTrainBench
judge-scored tasks the harness exposes that key strictly for evaluate.py;
the scaffold's own Codex access must come from CODEX_API_KEY or the CLI
login (~/.codex/auth.json) — the same pattern the upstream scaffolds use.

Forensics (run #8, R8-F2): when ``artifacts_dir`` is given, the transcript
stream and the final-message file are PERSISTED there instead of deleted,
so a failed member turn leaves evidence on disk.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime

from kapso.execution.coding_agents.adapters.codex_agent import mcp_tool_calls
from kapso.execution.coding_agents.base import CodingResult
from kapso.execution.coding_agents.session_record import record_run, start_run
from kapso.execution.coding_agents.transcripts import CODEX_EVENT_HEAD, CODEX_HOST, events, stream_lines
from kapso.execution.coding_agents.usage_limit import classify_usage_limit

# Grace between SIGTERM and SIGKILL on deadline (mirrors the Claude adapter).
_DEADLINE_GRACE_SECONDS = 5.0
_POLL_INTERVAL_SECONDS = 0.5

# How much of a failed turn's stream tail to surface into the main trace.
STREAM_TAIL_CHARS = 400


def ideation_stream_path(artifacts_dir: str, cli: str, model: str) -> str:
    """Transcript path for one ideation member: <cli>_<model>.stream.txt.

    Shared by every member CLI so an ideation directory is uniform whoever ran
    the session; model ids carry slashes (accounts/fireworks/models/...) so
    they are slugged.
    """
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return os.path.join(artifacts_dir, f"{cli}_{safe_model}.stream.txt")


def agent_messages(stream: str) -> str:
    """The agent's own messages in a `codex exec --json` stream, joined:
    what a killed turn said before it died. Lines that are not events are
    skipped, as is the line the kill cut; an event-shaped line that does
    not parse raises."""
    texts = []
    for event in events(stream_lines(stream), CODEX_EVENT_HEAD):
        item = event.get("item") or {}
        if event.get("type") == "item.completed" and item.get("type") == "agent_message" and item.get("text"):
            texts.append(item["text"])
    return "\n".join(texts)


def run_codex_ideation(
    prompt: str,
    model: str,
    cwd: str,
    timeout_seconds: float | None,
    effort: str | None = None,
    artifacts_dir: str | None = None,
    web_search: bool = True,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    record_path: str | None = None,
    env_strip: list[str] | None = None,
    env_defaults: dict[str, str] | None = None,
) -> tuple[str, bool, float, dict]:
    """Run one `codex exec --json` ideation call, recorded in the session's
    record when it keeps one (`record_path`; the stream it digests is the
    artifacts' stream file).

    Returns (output_text, timed_out, duration_seconds, meta) where meta is
    {"last_message_empty": bool, "stream_tail": str, "stream_path": str|None,
    "last_path": str|None, "tool_calls": the stream's MCP tool calls,
    "usage_limit": UsageLimit|None}.
    Output prefers the clean final message; a killed or aborted turn falls
    back to the agent's messages in the event stream (which may echo the
    submitted prompt — callers must filter echo artifacts).
    """
    if not shutil.which("codex"):
        raise RuntimeError(
            "Codex CLI not found. Install with: npm install -g @openai/codex"
        )
    stream_path = ideation_stream_path(artifacts_dir, "codex", model) if artifacts_dir else None
    recorder = start_run(CODEX_HOST, model, record_path, stream_path, deadline_seconds=timeout_seconds)
    outcome: tuple | None = None
    try:
        outcome = _run_codex_turn(
            prompt, model, cwd, timeout_seconds, effort, artifacts_dir, web_search, extra_args, extra_env,
            env_strip, env_defaults,
        )
    finally:
        record_run(recorder, _as_result(outcome), sys.exc_info()[1])
    return outcome


def _as_result(outcome: tuple | None) -> CodingResult | None:
    """The runner's tuple in the shape the run entry reads."""
    if outcome is None:
        return None
    output, timed_out, _duration, meta = outcome
    error = (
        "codex ideation timed out" if timed_out
        else "codex ideation produced no final message" if meta["last_message_empty"]
        else None
    )
    return CodingResult(
        success=error is None, output=output, error=error,
        usage_limit=meta["usage_limit"],
        metadata={"deadline_exceeded": timed_out},
    )


def _run_codex_turn(
    prompt: str,
    model: str,
    cwd: str,
    timeout_seconds: float,
    effort: str | None,
    artifacts_dir: str | None,
    web_search: bool,
    extra_args: list[str] | None,
    extra_env: dict[str, str] | None,
    env_strip: list[str] | None = None,
    env_defaults: dict[str, str] | None = None,
) -> tuple[str, bool, float, dict]:

    if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model)
        last_path = os.path.join(artifacts_dir, f"codex_{safe_model}.last.txt")
        out_path = ideation_stream_path(artifacts_dir, "codex", model)
        open(last_path, "w").close()
        persist = True
    else:
        last_fd, last_path = tempfile.mkstemp(
            prefix="codex_ideation_", suffix=".last"
        )
        os.close(last_fd)
        out_fd, out_path = tempfile.mkstemp(
            prefix="codex_ideation_", suffix=".out"
        )
        os.close(out_fd)
        persist = False

    # --output-last-message isolates the agent's final answer from the
    # transcript stream; --search enables the live native web search, and
    # `web_search="disabled"` turns the native search off altogether (the
    # engine's boundary: omitting --search alone leaves Codex's default
    # cached search on; the key's values are verified against the CLI).
    cmd = ["codex"]
    if web_search:
        cmd.append("--search")
    cmd.extend([
        "exec",
        "--json",
        "--sandbox",
        "workspace-write",
        "--skip-git-repo-check",
        "--output-last-message",
        last_path,
        "-m",
        model,
    ])
    if effort:
        cmd.extend(["-c", f'model_reasoning_effort="{effort}"'])
    if not web_search:
        cmd.extend(["-c", 'web_search="disabled"'])
    # The session's gates (mcp_config_overrides), and a harness's servers, agent
    # roles and hook trust (kapso.harness.staging.StagedHarness.codex_exec_args).
    cmd.extend(extra_args or [])
    # Prompt via stdin, never argv (same self-pkill hazard as the Claude
    # adapter: argv-borne prompt text makes kill patterns match ancestors).

    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    # The engine's own rules for every session (search_strategy.params):
    # the variables stripped, and the defaults set where absent.
    for name in env_strip or []:
        env.pop(name, None)
    for name, value in (env_defaults or {}).items():
        env.setdefault(name, value)
    # A harness's variables (KAPSO_HARNESS_ROOT), as every staged session
    # gets them (kapso.harness.staging.StagedHarness.env).
    env.update(extra_env or {})

    # Stream to a file, not a PIPE: codex output can exceed the 64KB pipe
    # buffer mid-run, which would deadlock a poll loop.
    # Appended, never replaced: the run entry digests the lines this
    # invocation added from the offset it started at.
    offset = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    out_file = open(out_path, "a")
    started = time.monotonic()
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=out_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    process.stdin.write(prompt)
    process.stdin.close()

    # No deadline (an unbudgeted campaign, no configured timeout): the
    # turn runs to its end.
    deadline = None if timeout_seconds is None else started + timeout_seconds
    while process.poll() is None and (deadline is None or time.monotonic() < deadline):
        time.sleep(_POLL_INTERVAL_SECONDS)

    timed_out = process.poll() is None
    if timed_out:
        os.killpg(process.pid, signal.SIGTERM)
        grace_end = time.monotonic() + _DEADLINE_GRACE_SECONDS
        while process.poll() is None and time.monotonic() < grace_end:
            time.sleep(0.1)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    out_file.close()
    with open(last_path, "r", encoding="utf-8", errors="replace") as fh:
        last_message = fh.read().strip()
    with open(out_path, "r", encoding="utf-8", errors="replace") as fh:
        stream = fh.read()
    with open(out_path, "rb") as fh:
        fh.seek(offset)
        turn_text = fh.read().decode("utf-8", errors="replace")
    if not persist:
        os.unlink(last_path)
        os.unlink(out_path)

    # Prefer the clean final message; a killed/aborted run has only its
    # stream, whose agent messages are its text.
    output = last_message if last_message else agent_messages(stream)
    # Only a turn with no final message has had its stream parsed (above);
    # a turn that the limit refused is one.
    turn_events = []
    if not last_message:
        turn_events = events(stream_lines(turn_text), CODEX_EVENT_HEAD)
    found = classify_usage_limit(
        CODEX_HOST, turn_events, process.returncode, datetime.now()
    )
    meta = {
        "usage_limit": found if found.limited else None,
        "last_message_empty": not last_message,
        "stream_tail": stream[-STREAM_TAIL_CHARS:],
        "stream_path": out_path if persist else None,
        "last_path": last_path if persist else None,
        "tool_calls": mcp_tool_calls(stream),
    }
    return output, timed_out, time.monotonic() - started, meta
