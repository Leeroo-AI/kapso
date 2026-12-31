"""Hermetic tests for the Codex coding-agent adapter.

A fake `codex` executable on PATH stands in for the real CLI: it records
argv and the child environment, honors --output-last-message, and switches
failure modes via FAKE_CODEX_MODE. Pins the adapter contract: env hygiene
(OPENAI_API_KEY passed through — CLI billing is pinned via config.toml's
preferred_auth_method — env_strip honored, env_defaults set-if-absent),
final-message-vs-stream output, deadline kill metadata, and fail-loud
error classification.
"""

import os
import stat
import tomllib
from pathlib import Path

import pytest

from kapso.execution.coding_agents.base import CodingAgentConfig
from kapso.execution.coding_agents.adapters.codex_agent import CodexCodingAgent, toml_string

FAKE_CODEX = r"""#!/usr/bin/env bash
last=""
model=""
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[i]}" in
    --output-last-message) last="${args[i+1]}" ;;
    -m) model="${args[i+1]}" ;;
  esac
done
cat > /dev/null
if [ -n "$FAKE_CODEX_ENVDUMP" ]; then env > "$FAKE_CODEX_ENVDUMP"; fi
if [ -n "$FAKE_CODEX_ARGDUMP" ]; then printf '%s\n' "$*" > "$FAKE_CODEX_ARGDUMP"; fi
echo "stream line"
case "$FAKE_CODEX_MODE" in
  sleep) sleep 60 ;;
  fail) exit 3 ;;
  nomsg) exit 0 ;;
  limit)
    echo '{"type":"error","message":"You’ve hit your usage limit."}'
    exit 1 ;;
  mcp)
    echo '{"type":"thread.started","thread_id":"thr-1"}'
    echo 'warning: Model metadata for `m1` not found. Defaulting to fallback metadata'
    echo '{"type":"item.started","item":{"id":"item_1","type":"mcp_tool_call","server":"leeroopedia","tool":"get_page","arguments":{"page_id":"P"},"result":null,"error":null,"status":"in_progress"}}'
    echo '{"type":"item.completed","item":{"id":"item_1","type":"mcp_tool_call","server":"leeroopedia","tool":"get_page","arguments":{"page_id":"P"},"result":{"content":[{"type":"text","text":"# P\n\n---\n*Credits remaining: 760*"}],"structured_content":{"result":"# P"}},"error":null,"status":"completed"}}'
    echo '{"type":"item.completed","item":{"id":"item_4","type":"mcp_tool_call","server":"leeroopedia","tool":"build_plan","arguments":{"goal":"g"},"result":null,"error":{"message":"MCP tool call requires approval, but approval policy is never"},"status":"failed"}}'
    echo '{"type":"item.completed","item":{"id":"item_2","type":"command_execution","command":"ls","status":"completed"}}'
    echo '{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"ok"}}'
    printf 'FINAL[%s]' "$model" > "$last" ;;
  *) printf 'FINAL[%s]' "$model" > "$last" ;;
esac
"""


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "codex"
    script.write_text(FAKE_CODEX)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    return workspace


def make_agent(workspace: Path, **agent_specific) -> CodexCodingAgent:
    config = CodingAgentConfig(
        agent_type="codex",
        model="m1",
        debug_model="dbg-model",
        agent_specific=agent_specific,
    )
    agent = CodexCodingAgent(config)
    agent.initialize(str(workspace))
    return agent


def test_success_env_hygiene_and_argv(tmp_path, fake_codex, monkeypatch):
    envdump = tmp_path / "env.txt"
    argdump = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_CODEX_ENVDUMP", str(envdump))
    monkeypatch.setenv("FAKE_CODEX_ARGDUMP", str(argdump))
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("STRIPME", "gone")
    monkeypatch.setenv("AMBIENT", "wins")

    agent = make_agent(
        fake_codex,
        effort="xhigh",
        env_strip=["STRIPME"],
        env_defaults={"AMBIENT": "loses", "FRESH": "applied"},
        env_overrides={"LANE": "0"},
    )
    result = agent.generate_code("do the thing")

    assert result.success and result.error is None
    assert result.output == "FINAL[m1]"
    assert result.cost == 0.0 and agent.get_cumulative_cost() == 0.0
    assert result.metadata["deadline_exceeded"] is False

    env = dict(
        line.split("=", 1) for line in envdump.read_text().splitlines() if "=" in line
    )
    # OPENAI_API_KEY passes through to the session: CLI billing is pinned
    # by preferred_auth_method in config.toml, and lane tooling needs the
    # key (absent-key sessions shipped 96-row hosted batches, 2026-08-12).
    assert env["OPENAI_API_KEY"] == "secret"
    assert "STRIPME" not in env
    assert env["AMBIENT"] == "wins"
    assert env["FRESH"] == "applied"
    assert env["LANE"] == "0"

    argv = argdump.read_text()
    assert "--sandbox danger-full-access" in argv
    assert 'model_reasoning_effort="xhigh"' in argv
    assert "--search" in argv


def test_deadline_kill_sets_metadata(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "sleep")
    agent = make_agent(fake_codex)
    result = agent.generate_code("slow", timeout_seconds=2)
    assert not result.success
    assert result.metadata["deadline_exceeded"] is True
    assert "deadline" in result.error


def test_nonzero_exit_surfaces_stream_tail(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "fail")
    agent = make_agent(fake_codex)
    result = agent.generate_code("boom")
    assert not result.success
    assert "code 3" in result.error
    assert "stream line" in result.output


def test_clean_exit_without_final_message_fails_loud(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "nomsg")
    agent = make_agent(fake_codex)
    result = agent.generate_code("quiet")
    assert not result.success
    assert "no final message" in result.error


def test_debug_mode_uses_debug_model_and_web_can_be_disabled(
    tmp_path, fake_codex, monkeypatch
):
    argdump = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_CODEX_ARGDUMP", str(argdump))
    agent = make_agent(fake_codex, web_search=False)
    result = agent.generate_code("dbg", debug_mode=True)
    assert result.success
    assert result.output == "FINAL[dbg-model]"
    assert "--search" not in argdump.read_text()


def test_stream_artifact_persists(tmp_path, fake_codex):
    artifact = tmp_path / "forensics" / "session.stream"
    agent = make_agent(fake_codex, stream_artifact_path=str(artifact))
    result = agent.generate_code("record me")
    assert result.success
    assert "stream line" in artifact.read_text()
    assert result.metadata["stream_path"] == str(artifact)


def test_generate_before_initialize_raises(fake_codex):
    config = CodingAgentConfig(
        agent_type="codex", model="m1", debug_model="m1", agent_specific={}
    )
    agent = CodexCodingAgent(config)
    with pytest.raises(RuntimeError, match="initialize"):
        agent.generate_code("x")


def test_mcp_servers_become_config_overrides(tmp_path, fake_codex, monkeypatch):
    argdump = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_CODEX_ARGDUMP", str(argdump))
    agent = make_agent(
        fake_codex,
        mcp_servers={
            "gated-knowledge": {
                "command": "/env/bin/python",
                "args": ["-m", "kapso.gated_mcp.server"],
                "cwd": "/repo",
                "env": {"MCP_ENABLED_GATES": "repo_memory"},
            }
        },
    )
    result = agent.generate_code("with mcp")
    assert result.success
    argv = argdump.read_text()
    assert 'mcp_servers.gated-knowledge.command="/env/bin/python"' in argv
    assert 'mcp_servers.gated-knowledge.args=["-m", "kapso.gated_mcp.server"]' in argv
    assert 'mcp_servers.gated-knowledge.cwd="/repo"' in argv
    assert 'mcp_servers.gated-knowledge.env={MCP_ENABLED_GATES = "repo_memory"}' in argv
    # exec cannot ask: a building session's calls were cancelled as needing
    # approval, without a sandbox too (Codex CLI 0.179.0, 2026-12-30).
    assert 'mcp_servers.gated-knowledge.default_tools_approval_mode="approve"' in argv


def test_hosted_mcp_server_becomes_a_url_override(tmp_path, fake_codex, monkeypatch):
    """A hosted gate ({type: http, url, timeout}) mounts as
    `mcp_servers.<name>.url` — `codex mcp add --url` — with the claude-shaped
    millisecond timeout as `tool_timeout_sec`, and no command/args/env keys."""
    argdump = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_CODEX_ARGDUMP", str(argdump))
    agent = make_agent(
        fake_codex,
        mcp_servers={
            "leeroopedia": {
                "type": "http",
                "url": "https://mcp.leeroopedia.com/mcp?token=kpsk_x",
                "timeout": 600_000,
            }
        },
    )
    assert agent.generate_code("with hosted mcp").success
    argv = argdump.read_text()
    assert 'mcp_servers.leeroopedia.url="https://mcp.leeroopedia.com/mcp?token=kpsk_x"' in argv
    assert "mcp_servers.leeroopedia.tool_timeout_sec=600" in argv
    # exec never prompts: a read-only sandbox refused the call as "requires
    # approval" until the gate's tools were pre-approved (live 2026-10-02).
    # Pre-approved: `auto` leaves a hosted gate's call refused under the
    # read-only sandbox an inference session runs in (WP4's proof run).
    assert 'mcp_servers.leeroopedia.default_tools_approval_mode="approve"' in argv
    assert "mcp_servers.leeroopedia.command" not in argv
    assert "mcp_servers.leeroopedia.env" not in argv


def test_unsafe_mcp_server_name_rejected(fake_codex):
    with pytest.raises(ValueError, match="TOML-bare-key"):
        make_agent(fake_codex, mcp_servers={"bad name!": {"command": "x"}})


def test_streaming_tees_to_console_and_artifact(tmp_path, fake_codex, capfd):
    artifact = tmp_path / "s.stream"
    agent = make_agent(
        fake_codex, streaming=True, stream_artifact_path=str(artifact)
    )
    result = agent.generate_code("stream me")
    assert result.success
    assert "stream line" in artifact.read_text()
    assert "[codex] stream line" in capfd.readouterr().out


def test_buffered_by_default_no_console_output(tmp_path, fake_codex, capfd):
    artifact = tmp_path / "s.stream"
    agent = make_agent(fake_codex, stream_artifact_path=str(artifact))
    result = agent.generate_code("quiet stream")
    assert result.success
    assert "stream line" in artifact.read_text()
    assert "[codex]" not in capfd.readouterr().out


def test_none_timeout_is_the_default_deadline(tmp_path, fake_codex):
    """A lane with no implementation_timeout and no time budget hands the
    adapter timeout=None (the strategy's "unbounded"); that is the default
    deadline, not a crash (live L2 on codex, 2026-09-04)."""
    assert make_agent(tmp_path, timeout=None)._timeout == 3600.0
    assert make_agent(tmp_path, timeout=120)._timeout == 120.0


def test_mcp_tool_calls_are_read_from_the_json_stream(tmp_path, fake_codex, monkeypatch):
    """Sessions always run --json; the mcp_tool_call items become the same
    tool_calls metadata the claude adapter returns (per-gate telemetry),
    merged-stderr noise is not an event, and the final answer still comes
    from --output-last-message."""
    argdump = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_CODEX_ARGDUMP", str(argdump))
    monkeypatch.setenv("FAKE_CODEX_MODE", "mcp")
    result = make_agent(fake_codex).generate_code("use the gate")
    assert result.success and result.output == "FINAL[m1]"
    assert "--json" in argdump.read_text().split()
    assert result.metadata["cli_session_id"] == "thr-1"
    assert result.metadata["tool_call_count"] == 2
    assert result.metadata["tool_calls"] == [
        {"name": "mcp__leeroopedia__get_page", "input": {"page_id": "P"},
         "result": "# P\n\n---\n*Credits remaining: 760*"},
        {"name": "mcp__leeroopedia__build_plan", "input": {"goal": "g"}, "result": ""},
    ]


@pytest.mark.parametrize("text", [
    "stop \U0001F6D1",
    "a\x7fb",
    "tab\there\nnew line, \"quotes\", a \\ and \x01",
])
def test_toml_string_reads_back_as_the_text(text):
    assert tomllib.loads(f"x = {toml_string(text)}")["x"] == text
