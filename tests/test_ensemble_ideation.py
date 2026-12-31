"""Hermetic tests for ensemble ideation in the generic strategy.

Pins the fan-out contract: parallel CLI members pool <solution> candidates,
a selector-critic chooses one, failures degrade softly, and — critically —
omitting the config keeps the single-session path byte-identical.
"""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import kapso.execution.coding_agents.factory as factory_module
import kapso.execution.search_strategies.generic.codex_ideation as codex_module
import kapso.execution.search_strategies.generic.ideation as ideation_module
from kapso.core.roles import resolve_members, resolve_optional, resolve_role
from kapso.execution.inbox import leave_note, notes_path
from kapso.execution.memories.repo_memory import RepoMemoryManager
from kapso.execution.search_strategies.generic.ideation import (
    ENSEMBLE_SPLIT_SELECTOR_MIN_SECONDS,
    normalize_ensemble_time_split,
)
from kapso.execution.search_strategies.generic.strategy import GenericSearch
from kapso.execution.coding_agents.usage_limit import UsageLimit
from strategy_support import every_prompt_slot, generic_params, packaged_hosts

HOSTS = {**packaged_hosts(), "oss_claude_code": {"model": "m", "base_url": "http://x", "auth_token_env": "K"}}

CODEX_MEMBER = {"cli": "codex", "model": "gpt-5.6-sol", "effort": "xhigh", "lens": "data"}
CLAUDE_MEMBER = {"cli": "claude_code", "model": "claude-fable-5", "effort": "xhigh", "lens": "recipe"}
SELECTOR = {"cli": "claude_code", "model": "claude-fable-5", "effort": "xhigh"}

# Real candidates are plans, not phrases; keep test candidates above the
# degenerate-artifact floor AND the selector's malformed-emission floor
# (MIN_SELECTED_SOLUTION_CHARS).
def _plan(name):
    return (f"# Core Idea\n{name}: " + "concrete codable step. " * 10).strip()



# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad",
    [
        [],
        "not-a-list",
        [{"cli": "gemini", "model": "x"}],
        [{"cli": "codex", "model": " "}],
        [{"cli": "codex", "model": "m", "unknown_key": 1}],
    ],
)
def test_invalid_ensemble_configs_raise(bad):
    with pytest.raises(ValueError):
        resolve_members(HOSTS, generic_params(), bad)


def _config(**ideation):
    return SimpleNamespace(
        params=generic_params(ideation={"candidates_per_member": 3, **ideation}), hosts=HOSTS,
    )


def test_ensemble_requires_selector_and_selector_cli_is_validated():
    with _patched_super_init():
        with pytest.raises(ValueError, match="needs a selector"):
            GenericSearch(_config(ensemble=[dict(CODEX_MEMBER)]))
        # A selector names a host the table has; codex and claude_code are
        # the legal selector CLIs.
        with pytest.raises(ValueError, match="is not in hosts"):
            GenericSearch(_config(ensemble=[dict(CLAUDE_MEMBER)], selector={"cli": "gemini", "model": "m"}))
        # A valid MEMBER host that cannot read the worktree is still no
        # selector: the OSS host fails the selector-specific check, not
        # member validation.
        with pytest.raises(ValueError, match="selector.cli must be one of claude_code, codex"):
            GenericSearch(_config(ensemble=[dict(CLAUDE_MEMBER)], selector={"cli": "oss_claude_code"}))


@contextmanager
def _patched_super_init():
    from kapso.execution.search_strategies.base import SearchStrategy

    original = SearchStrategy.__init__

    def fake_init(self, config, workspace_dir=None, import_from_checkpoint=False):
        self.params = config.params or {}

    SearchStrategy.__init__ = fake_init
    yield
    SearchStrategy.__init__ = original


# ---------------------------------------------------------------------------
# Fan-out harness (mirrors test_parent_selection's detached-view scaffolding)
# ---------------------------------------------------------------------------


def make_ensemble_strategy(
    tmp_path,
    monkeypatch,
    *,
    ensemble,
    selector,
    claude_output,
    selector_output,
    codex_output,
    codex_timed_out=False,
    claude_success=True,
    selector_success=True,
    web=True,
    candidates_per_member=3,
    codex_tool_calls=(),
    usage_limit=None,
):
    events = {"claude_prompts": [], "codex_calls": [], "configs": []}
    selected_dir = str(tmp_path / "selected-parent")

    class FakeWorkspace:
        repo = object()

        @contextmanager
        def materialize_ref(self, ref):
            Path(selected_dir).mkdir(exist_ok=True)
            yield selected_dir

    class FakeAgent:
        def __init__(self, config):
            events["configs"].append(config)
            self._model = config.model
            # Member sessions carry the gate servers (possibly empty dict);
            # the selector config has no mcp_servers key at all.
            self._is_selector = "mcp_servers" not in config.agent_specific

        def initialize(self, workspace):
            pass

        def generate_code(self, prompt):
            events["claude_prompts"].append((self._is_selector, prompt))
            if self._is_selector:
                return SimpleNamespace(
                    success=selector_success,
                    output=selector_output if selector_success else "",
                    error=None if selector_success else "boom",
                    metadata={"tool_calls": []},
                    usage_limit=usage_limit,
                )
            return SimpleNamespace(
                success=claude_success,
                output=claude_output if claude_success else "",
                error=None if claude_success else "CLI exited with code 1",
                metadata={"tool_calls": []},
            )

        def get_cumulative_cost(self):
            return 1.0

        def cleanup(self):
            pass

    def fake_codex(prompt, model, cwd, timeout_seconds, effort=None, artifacts_dir=None,
                   web_search=True, extra_args=None, extra_env=None, record_path=None, env_strip=None, env_defaults=None):
        events["codex_calls"].append(
            {"model": model, "cwd": cwd, "timeout": timeout_seconds,
             "effort": effort, "artifacts_dir": artifacts_dir, "prompt": prompt,
             "web_search": web_search, "env_strip": env_strip, "env_defaults": env_defaults,
             "extra_args": extra_args}
        )
        meta = {
            "last_message_empty": not codex_output,
            "stream_tail": "",
            "stream_path": None,
            "last_path": None,
            "tool_calls": codex_tool_calls,
            "usage_limit": usage_limit,
        }
        return codex_output, codex_timed_out, 1.0, meta

    monkeypatch.setattr(factory_module.CodingAgentFactory, "create", classmethod(lambda cls, config: FakeAgent(config)))
    monkeypatch.setattr(codex_module, "run_codex_ideation", fake_codex)
    monkeypatch.setattr(
        ideation_module, "get_mcp_config", lambda **kw: ({}, [])
    )
    monkeypatch.setattr(
        RepoMemoryManager, "load_from_git_branch",
        classmethod(lambda cls, repo, branch: {}),
    )
    monkeypatch.setattr(
        RepoMemoryManager, "render_summary_and_toc",
        classmethod(lambda cls, doc, max_chars=2500: "memory"),
    )

    strategy = GenericSearch.__new__(GenericSearch)
    strategy.harness = None
    strategy.workspace = FakeWorkspace()
    strategy.workspace_dir = str(tmp_path / "root")
    strategy.experiment_history_path = str(tmp_path / "history.json")
    strategy.ideation_gates = []
    strategy.gate_failure_policy = "skip"
    strategy.bank_serving = None
    strategy.kg_index_path = None
    strategy.kg_config_path = None
    strategy.experience_intro_path = None
    strategy.hosted = None
    params = generic_params(ideation={"timeout": 600, "web": web})
    strategy.hosts = HOSTS
    strategy.ideation_role = resolve_role(HOSTS, params, "ideation")
    strategy.budget_snapshot = None
    strategy.budget_snapshot_monotonic = None
    strategy.iteration_count = 0
    strategy.harness = None
    strategy.env_strip = []
    strategy.env_defaults = {}
    strategy.ideation_ensemble = resolve_members(HOSTS, params, ensemble)
    strategy.ideation_selector = resolve_optional(HOSTS, params, selector, name="selector")
    # Mirror __init__-set attributes the ensemble path reads (stub gotcha:
    # every new GenericSearch instance attribute must be added here too).
    strategy.llm = None
    strategy.node_history = []
    strategy.problem_handler = SimpleNamespace(maximize_scoring=False)
    strategy.ideation_lens_planner = None
    strategy.node_expansion_value = 1
    strategy.expansion_lane_env = None
    strategy.shared_cache_dir = None
    strategy.shared_artifacts_brief = "No shared-cache artifacts registered yet."
    strategy.ideation_candidates_per_member = candidates_per_member
    strategy.ensemble_time_split = None
    return strategy, events


def test_fanout_pools_candidates_and_selector_choice_wins(tmp_path, monkeypatch):
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude A')}</solution>"
                      f"<solution>{_plan('claude B')}</solution>",
        codex_output=f"noise <solution>{_plan('codex A')}</solution> noise",
        selector_output=(
            "<selection_reasoning>codex A is time-fit</selection_reasoning>"
            f"<solution>{_plan('the synthesized winner')}</solution>"
        ),
    )
    (solution,), sections, telemetry = strategy._generate_solution("problem", "main")

    assert solution == _plan("the synthesized winner")
    # selector prompt carried every pooled candidate
    selector_prompts = [p for is_sel, p in events["claude_prompts"] if is_sel]
    assert len(selector_prompts) == 1
    for text in (_plan("codex A"), _plan("claude A"), _plan("claude B")):
        assert text in selector_prompts[0]
    # member + selector costs both counted
    assert telemetry["cost_usd"] == pytest.approx(2.0)
    # codex ran in the materialized worktree with its own model/effort
    assert events["codex_calls"][0]["model"] == "gpt-5.6-sol"
    assert events["codex_calls"][0]["effort"] == "xhigh"


def test_every_member_mounts_the_gates_and_is_told_how_to_use_them(tmp_path, monkeypatch):
    """The gates reach a claude member through its session config and a codex
    member through the CLI's overrides, their tools approved up front (under
    a sandbox `codex exec` refuses a call it would have to ask about); each
    member's prompt describes them, and a codex member's calls are counted."""
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude A')}</solution>",
        codex_output=f"<solution>{_plan('codex A')}</solution>",
        selector_output=f"<solution>{_plan('winner')}</solution>",
        codex_tool_calls=[{"name": "mcp__gated-knowledge__get_top_experiments", "input": {"k": 5}, "result": "none"}],
    )
    monkeypatch.setattr(
        ideation_module, "get_mcp_config",
        lambda **kw: (
            {"leeroopedia": {"type": "http", "url": "https://mcp.leeroopedia.com/mcp?token=x", "timeout": 600000},
             "gated-knowledge": {"command": "python", "args": ["-m", "kapso.gated_mcp.server"], "env": {"MCP_ENABLED_GATES": "experiment_history"}}},
            ["mcp__leeroopedia__search_knowledge", "mcp__leeroopedia__review_plan", "mcp__gated-knowledge__get_top_experiments"],
        ),
    )
    _, _, telemetry = strategy._generate_solution("problem", "main")

    member_prompts = [p for is_sel, p in events["claude_prompts"] if not is_sel]
    assert len(member_prompts) == 1
    assert "### Leeroopedia (MCP Tools)" in member_prompts[0]
    assert "**review_plan**" in member_prompts[0]
    assert "{{knowledge_tools}}" not in member_prompts[0]

    codex_call = events["codex_calls"][0]
    assert "### Leeroopedia (MCP Tools)" in codex_call["prompt"]
    assert "{{knowledge_tools}}" not in codex_call["prompt"]
    assert 'mcp_servers.gated-knowledge.command="python"' in codex_call["extra_args"]
    for server in ("leeroopedia", "gated-knowledge"):
        assert f'mcp_servers.{server}.default_tools_approval_mode="approve"' in codex_call["extra_args"]
    assert telemetry["experiment_history.get_top_experiments"] == 1


def test_every_member_and_the_selector_read_the_campaigns_notes(tmp_path, monkeypatch):
    """A note the person left (`kapso inbox note`) reaches each member's
    prompt, whatever its host, and the selector's: the selector writes the
    solution that gets built."""
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude A')}</solution>",
        codex_output=f"<solution>{_plan('codex A')}</solution>",
        selector_output=f"<solution>{_plan('winner')}</solution>",
    )
    # Every slot by name: a variable substituted after the notes would rewrite them.
    note = "Prefer the cheaper candidate from here on.\nThe GPU box goes away at 18:00 UTC.\n" + every_prompt_slot()
    leave_note(notes_path(strategy.workspace_dir), note)

    strategy._generate_solution("problem", "main")

    prompts = {
        "codex member": events["codex_calls"][0]["prompt"],
        **{("selector" if is_selector else "claude member"): prompt for is_selector, prompt in events["claude_prompts"]},
    }
    assert sorted(prompts) == ["claude member", "codex member", "selector"]
    for session, prompt in prompts.items():
        assert prompt.count("## Notes from the person running this campaign") == 1, session
        assert note in prompt, session


def test_selector_failure_falls_back_to_first_claude_candidate(tmp_path, monkeypatch):
    strategy, _ = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude first')}</solution>",
        codex_output=f"<solution>{_plan('codex first')}</solution>",
        selector_output="",
        selector_success=False,
    )
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert solution == _plan("claude first")


def test_all_members_failing_falls_back_to_template(tmp_path, monkeypatch):
    strategy, _ = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output="",
        claude_success=False,
        codex_output="short",  # below salvage floor, no tags
        codex_timed_out=True,
        selector_output="unused",
    )
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert "Fallback solution due to ideation failure" in solution


def test_single_candidate_skips_selector(tmp_path, monkeypatch):
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER)],
        selector=dict(SELECTOR),
        claude_output="unused",
        codex_output=f"<solution>{_plan('only codex')}</solution>",
        selector_output="unused",
    )
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert solution == _plan("only codex")
    assert not [p for is_sel, p in events["claude_prompts"] if is_sel]


def test_codex_timeout_salvages_substantive_output(tmp_path, monkeypatch):
    long_untagged = "research notes about datasets " * 20
    strategy, _ = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER)],
        selector=dict(SELECTOR),
        claude_output="unused",
        codex_output=long_untagged,
        codex_timed_out=True,
        selector_output="unused",
    )
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert "Salvaged from a deadline-terminated ideation session" in solution
    assert "research notes" in solution


@pytest.mark.parametrize(
    "usage_limit, sessions",
    [
        (None, 2),
        (UsageLimit(limited=True, host="codex"), 1),
    ],
)
def test_a_usage_limit_ends_the_member_and_selector_retries(
    tmp_path,
    monkeypatch,
    usage_limit,
    sessions,
):
    """A member with no candidates and a failed selector are each run
    again, unless the account's usage limit is why."""
    strategy, events = make_ensemble_strategy(
        tmp_path,
        monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude A')}</solution>"
        f"<solution>{_plan('claude B')}</solution>",
        codex_output="",
        selector_output="unused",
        selector_success=False,
        usage_limit=usage_limit,
    )
    strategy._generate_solution("problem", "main")

    assert len(events["codex_calls"]) == sessions
    assert (
        len([p for is_selector, p in events["claude_prompts"] if is_selector])
        == sessions
    )


# ---------------------------------------------------------------------------
# Ensemble time split (design #5): default = NO split, each role gets the
# full ideation clamp; the optional knob restores the fractional carve-up.
# ---------------------------------------------------------------------------

def _run_two_member_round(strategy):
    """One ensemble round with a 3-candidate pool, so the selector runs."""
    return strategy._generate_solution("problem", "main")


def _timing_fixture(tmp_path, monkeypatch):
    return make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude A')}</solution>"
                      f"<solution>{_plan('claude B')}</solution>",
        codex_output=f"<solution>{_plan('codex A')}</solution>",
        selector_output=f"<solution>{_plan('the winner')}</solution>",
    )


def test_no_split_gives_each_role_the_full_clamp(tmp_path, monkeypatch):
    strategy, events = _timing_fixture(tmp_path, monkeypatch)
    # Distinct values per clamp call prove WHEN each role's deadline is
    # computed: members take the pre-fan-out clamp, the selector recomputes
    # its own AFTER the members finish (seeing budget they did not spend).
    clamp_values = iter([600.0, 333.0])
    strategy._clamped_timeout = lambda seconds: next(clamp_values)

    _run_two_member_round(strategy)

    assert events["codex_calls"][0]["timeout"] == 600.0
    member_configs = [
        c for c in events["configs"] if "mcp_servers" in c.agent_specific
    ]
    selector_configs = [
        c for c in events["configs"] if "mcp_servers" not in c.agent_specific
    ]
    assert [c.agent_specific["timeout"] for c in member_configs] == [600.0]
    assert [c.agent_specific["timeout"] for c in selector_configs] == [333.0]


def test_split_carves_the_prefanout_clamp_with_the_floor(tmp_path, monkeypatch):
    strategy, events = _timing_fixture(tmp_path, monkeypatch)
    strategy.ensemble_time_split = normalize_ensemble_time_split(
        {"member_fraction": 0.7, "selector_fraction": 0.3}
    )
    calls = []

    def counting_clamp(seconds):
        calls.append(seconds)
        return 600.0

    strategy._clamped_timeout = counting_clamp

    _run_two_member_round(strategy)

    # 600 * 0.7 = 420 for members; 600 * 0.3 = 180 loses to the 240 floor.
    assert events["codex_calls"][0]["timeout"] == 420.0
    member_configs = [
        c for c in events["configs"] if "mcp_servers" in c.agent_specific
    ]
    selector_configs = [
        c for c in events["configs"] if "mcp_servers" not in c.agent_specific
    ]
    assert [c.agent_specific["timeout"] for c in member_configs] == [420.0]
    assert [c.agent_specific["timeout"] for c in selector_configs] == [240.0]
    # Split semantics: the shares are carved from the one pre-fan-out clamp;
    # the selector's is then bounded by the room read when it launches (a
    # second reading that can only lower it, never a recompute of the split).
    assert calls == [600, 600]


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-mapping",
        {"member_fraction": 0.7},
        {"selector_fraction": 0.3},
        {"member_fraction": 0.7, "selector_fraction": 0.3, "extra": 1},
        {"member_fraction": 0.0, "selector_fraction": 0.3},
        {"member_fraction": 7, "selector_fraction": 0.3},
        {"member_fraction": True, "selector_fraction": 0.3},
        {"member_fraction": 0.7, "selector_fraction": 0.3,
         "selector_min_seconds": -1},
    ],
)
def test_malformed_ensemble_time_split_raises(bad):
    with pytest.raises(ValueError, match="ensemble_time_split"):
        normalize_ensemble_time_split(bad)


def test_ensemble_time_split_normalization():
    assert normalize_ensemble_time_split(None) is None
    # The selector floor defaults from its single sourced home.
    assert normalize_ensemble_time_split(
        {"member_fraction": 0.7, "selector_fraction": 0.3}
    ) == {
        "member_fraction": 0.7,
        "selector_fraction": 0.3,
        "selector_min_seconds": float(ENSEMBLE_SPLIT_SELECTOR_MIN_SECONDS),
    }
    assert normalize_ensemble_time_split(
        {"member_fraction": 0.5, "selector_fraction": 0.5,
         "selector_min_seconds": 60}
    )["selector_min_seconds"] == 60.0


def test_malformed_ensemble_time_split_raises_at_init():
    with _patched_super_init():
        with pytest.raises(ValueError, match="ensemble_time_split"):
            GenericSearch(_config(
                ensemble=[dict(CLAUDE_MEMBER)], selector=dict(SELECTOR),
                ensemble_time_split={"member_fraction": 0.7},
            ))


def test_no_ensemble_runs_the_ideation_role_alone(tmp_path, monkeypatch):
    """No ensemble: one member, the ideation role, one candidate, no
    addendum and no selector — the same machinery, on the role's host."""
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=None,
        selector=None,
        claude_output=f"<solution>{_plan('single path')}</solution>",
        codex_output="never called",
        selector_output="never called",
        candidates_per_member=1,
    )
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert solution == _plan("single path")
    assert events["codex_calls"] == []
    assert len(events["claude_prompts"]) == 1
    (is_selector, prompt), = events["claude_prompts"]
    assert not is_selector and "ONE member of an ideation ensemble" not in prompt
    assert events["configs"][0].model == HOSTS["claude_code"]["model"]


# ---------------------------------------------------------------------------
# Codex runner unit
# ---------------------------------------------------------------------------

def test_codex_runner_builds_command_and_strips_openai_key(tmp_path, monkeypatch):
    captured = {}

    class FakeProcess:
        pid = 4242
        returncode = 0

        def poll(self):
            return 0

        def wait(self):
            return 0

    class FakeStdin:
        def __init__(self):
            self.data = ""
            self.closed = False

        def write(self, text):
            self.data += text

        def close(self):
            self.closed = True

    def fake_popen(cmd, cwd, env, stdin, stdout, stderr, text, start_new_session):
        captured.update(cmd=cmd, cwd=cwd, env=env, start_new_session=start_new_session)
        stdout.write("transcript echo of the prompt, then duplicates")
        last_path = cmd[cmd.index("--output-last-message") + 1]
        with open(last_path, "w") as fh:
            fh.write("<solution>from codex</solution>")
        proc = FakeProcess()
        proc.stdin = FakeStdin()
        captured["stdin_obj"] = proc.stdin
        return proc

    monkeypatch.setattr(codex_module.shutil, "which", lambda name: "/usr/bin/codex")
    monkeypatch.setattr(codex_module.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("OPENAI_API_KEY", "leak-me-not")

    output, timed_out, duration, meta = codex_module.run_codex_ideation(
        prompt="the prompt",
        model="gpt-5.6-sol",
        cwd=str(tmp_path),
        timeout_seconds=5,
        effort="xhigh",
    )

    assert output == "<solution>from codex</solution>"
    assert timed_out is False
    assert duration >= 0
    assert meta["last_message_empty"] is False
    assert captured["cmd"][:7] == [
        "codex", "--search", "exec", "--json", "--sandbox", "workspace-write",
        "--skip-git-repo-check",
    ]
    assert "--output-last-message" in captured["cmd"]
    assert "gpt-5.6-sol" in captured["cmd"]
    assert 'model_reasoning_effort="xhigh"' in captured["cmd"]
    # the prompt must NEVER appear in argv (self-pkill hazard, run #8):
    assert "the prompt" not in captured["cmd"]
    assert captured["stdin_obj"].data == "the prompt"
    assert captured["stdin_obj"].closed is True
    assert "OPENAI_API_KEY" not in captured["env"]
    assert captured["cwd"] == str(tmp_path)
    assert captured["start_new_session"] is True


def test_codex_runner_missing_cli_fails_loud(monkeypatch, tmp_path):
    monkeypatch.setattr(codex_module.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Codex CLI not found"):
        codex_module.run_codex_ideation(
            prompt="p", model="m", cwd=str(tmp_path), timeout_seconds=1
        )


def test_pool_hygiene_drops_degenerate_and_duplicate_candidates(tmp_path, monkeypatch):
    real_plan = "# Core Idea\nswap the dataset for in-domain CoT " + "x" * 80
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        # codex echo artifacts: a tag-phrase fragment and a duplicate of the
        # claude candidate must both be dropped before the selector runs.
        codex_output=(
            "<solution> and </solution>"
            f"<solution>{real_plan}</solution>"
            f"<solution>{real_plan}</solution>"
        ),
        claude_output=f"<solution>{real_plan}</solution>",
        selector_output="unused",
    )
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    # after hygiene only ONE candidate remains -> selector skipped entirely
    assert solution == real_plan
    assert not [p for is_sel, p in events["claude_prompts"] if is_sel]


def test_codex_zero_candidates_retries_once(tmp_path, monkeypatch):
    calls = {"n": 0}
    plan = _plan("second try")

    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER)],
        selector=dict(SELECTOR),
        claude_output="unused",
        codex_output="unused",
        selector_output="unused",
    )

    def flaky_codex(prompt, model, cwd, timeout_seconds, effort=None, artifacts_dir=None, web_search=True, extra_args=None, extra_env=None, record_path=None, env_strip=None, env_defaults=None):
        calls["n"] += 1
        meta = {
            "last_message_empty": calls["n"] == 1,
            "stream_tail": "boom",
            "stream_path": None,
            "last_path": None,
            "tool_calls": [],
            "usage_limit": None,
        }
        if calls["n"] == 1:
            return "", False, 1.0, meta
        return f"<solution>{plan}</solution>", False, 1.0, meta

    monkeypatch.setattr(codex_module, "run_codex_ideation", flaky_codex)
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert calls["n"] == 2
    assert solution == plan


def test_codex_timeout_does_not_retry(tmp_path, monkeypatch):
    calls = {"n": 0}
    strategy, _ = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER)],
        selector=dict(SELECTOR),
        claude_output="unused",
        codex_output="unused",
        selector_output="unused",
    )

    def timing_out_codex(prompt, model, cwd, timeout_seconds, effort=None, artifacts_dir=None, web_search=True, extra_args=None, extra_env=None, record_path=None, env_strip=None, env_defaults=None):
        calls["n"] += 1
        return (
            "short",
            True,
            1.0,
            {
                "last_message_empty": True,
                "stream_tail": "",
                "stream_path": None,
                "last_path": None,
                "tool_calls": [],
                "usage_limit": None,
            },
        )

    monkeypatch.setattr(codex_module, "run_codex_ideation", timing_out_codex)
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert calls["n"] == 1
    assert "Fallback solution due to ideation failure" in solution


def test_prompt_echo_candidates_are_dropped(tmp_path, monkeypatch):
    """A candidate that is verbatim part of OUR prompt is a transcript echo
    (run #8's 'blank template'), never a model contribution."""
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER)],
        selector=dict(SELECTOR),
        claude_output="unused",
        codex_output="PLACEHOLDER",
        selector_output="unused",
    )
    real = _plan("genuine")

    def echoing_codex(prompt, model, cwd, timeout_seconds, effort=None, artifacts_dir=None, web_search=True, extra_args=None, extra_env=None, record_path=None, env_strip=None, env_defaults=None):
        # echo a large verbatim chunk of the prompt inside solution tags,
        # plus one genuine candidate
        echo = prompt[100:600]
        out = f"<solution>{echo}</solution><solution>{real}</solution>"
        return (
            out,
            False,
            1.0,
            {
                "last_message_empty": False,
                "stream_tail": "",
                "stream_path": None,
                "last_path": None,
                "tool_calls": [],
                "usage_limit": None,
            },
        )

    monkeypatch.setattr(codex_module, "run_codex_ideation", echoing_codex)
    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert solution == real  # echo dropped -> single candidate -> selector skipped


def test_skeleton_candidates_never_reach_selector(tmp_path, monkeypatch):
    from kapso.execution.search_strategies.generic.ideation import (
        is_degenerate_ensemble_candidate,
    )
    skeleton = (
        "# Why This Approach\n[How this builds on previous experiments]\n"
        "# Solution Steps\n1. [First step with specific details]\n"
        "# Hyperparameters\n- param1: value1\n# Rationale\n[Why this works]"
    )
    assert is_degenerate_ensemble_candidate(skeleton)
    assert not is_degenerate_ensemble_candidate(_plan("real thing"))


def test_codex_artifacts_persist_when_dir_given(tmp_path, monkeypatch):
    class FakeStdin:
        def write(self, t): pass
        def close(self): pass

    class FakeProcess:
        pid = 4242
        stdin = FakeStdin()
        returncode = 0
        def poll(self): return 0
        def wait(self): return 0

    def fake_popen(cmd, cwd, env, stdin, stdout, stderr, text, start_new_session):
        stdout.write("stream contents")
        last_path = cmd[cmd.index("--output-last-message") + 1]
        with open(last_path, "w") as fh:
            fh.write("<solution>persisted</solution>")
        return FakeProcess()

    monkeypatch.setattr(codex_module.shutil, "which", lambda name: "/usr/bin/codex")
    monkeypatch.setattr(codex_module.subprocess, "Popen", fake_popen)
    art = str(tmp_path / "ideation")
    output, timed_out, duration, meta = codex_module.run_codex_ideation(
        prompt="p", model="gpt-5.6-sol", cwd=str(tmp_path),
        timeout_seconds=5, artifacts_dir=art,
    )
    assert output == "<solution>persisted</solution>"
    assert meta["stream_path"] and meta["last_path"]
    assert open(meta["stream_path"]).read() == "stream contents"
    assert open(meta["last_path"]).read() == "<solution>persisted</solution>"


def test_member_sessions_get_native_web_tools_when_web_is_on(tmp_path, monkeypatch):
    # claude_code and oss_claude_code members research with the CLIs' own
    # WebSearch/WebFetch — present in the whitelist exactly when ideation
    # web access is on (codex members carry --search instead).
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CLAUDE_MEMBER)], selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('web on')}</solution>",
        codex_output="", selector_output="",
    )
    strategy._generate_solution("problem", "main")
    member_tools = events["configs"][0].agent_specific["allowed_tools"]
    assert "WebSearch" in member_tools and "WebFetch" in member_tools

    strategy2, events2 = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CLAUDE_MEMBER)], selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('web off')}</solution>",
        codex_output="", selector_output="", web=False,
    )
    strategy2._generate_solution("problem", "main")
    member_tools2 = events2["configs"][0].agent_specific["allowed_tools"]
    assert "WebSearch" not in member_tools2 and "WebFetch" not in member_tools2
    # Off is binding under skip-permissions through the disallowed list.
    assert events2["configs"][0].agent_specific["disallowed_tools"] == ["WebSearch", "WebFetch"]


def test_oss_members_get_webfetch_but_never_websearch(tmp_path, monkeypatch):
    # WebSearch is server-executed; an OSS endpoint 400s any request whose
    # tools array carries it (verified live on Fireworks kimi-k3-fast).
    # OSS members keep client-side WebFetch only.
    oss = {"cli": "oss_claude_code", "effort": "max"}
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[oss], selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('oss web')}</solution>",
        codex_output="", selector_output="",
    )
    strategy._generate_solution("problem", "main")
    member_tools = events["configs"][0].agent_specific["allowed_tools"]
    assert "WebFetch" in member_tools
    assert "WebSearch" not in member_tools


def test_env_strip_reaches_member_and_selector_session_configs(tmp_path, monkeypatch):
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude only')}</solution>",
        codex_output=f"<solution>{_plan('codex only')}</solution>",
        selector_output=(
            "<selection_reasoning>fine</selection_reasoning>"
            "<solution>winner</solution>"
        ),
    )
    strategy.env_strip = ["OPENAI_API_KEY"]

    strategy._generate_solution("problem", "main")

    # Containment boundary: every Claude session the strategy spawns (member
    # AND selector) must carry the strip list, or an agent inherits the
    # orchestrator's own LLM credential on official non-judge runs.
    assert events["configs"], "harness captured no session configs"
    for config in events["configs"]:
        assert config.agent_specific["env_strip"] == ["OPENAI_API_KEY"]
    # The raw Codex calls (a Codex member, a Codex selector) carry the same
    # rule: the strip is the strategy's, not the host's.
    assert events["codex_calls"]
    for call in events["codex_calls"]:
        assert call["env_strip"] == ["OPENAI_API_KEY"]


def test_codex_selector_runs_web_on_and_choice_wins(tmp_path, monkeypatch):
    """A codex selector judges the pool via run_codex_ideation with web ON
    (selection verifies candidate claims against the live web); its
    <solution> choice wins and no claude selector session runs."""
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector={"cli": "codex", "model": "gpt-5.6-sol", "effort": "xhigh"},
        claude_output=f"<solution>{_plan('claude idea')}</solution>",
        codex_output=f"<solution>{_plan('codex idea')}</solution>",
        selector_output="unused",
    )
    selector_calls = []

    def prompt_aware_codex(prompt, model, cwd, timeout_seconds, effort=None,
                           artifacts_dir=None, web_search=True, extra_args=None, extra_env=None, record_path=None, env_strip=None, env_defaults=None):
        meta = {
            "last_message_empty": False,
            "stream_tail": "",
            "stream_path": None,
            "last_path": None,
            "tool_calls": [],
            "usage_limit": None,
        }
        if "### Candidate" in prompt:
            selector_calls.append({"web_search": web_search, "model": model,
                                   "effort": effort})
            return (
                "<selection_reasoning>codex judged</selection_reasoning>"
                f"<solution>{_plan('the winner')}</solution>",
                False, 1.0, meta,
            )
        return f"<solution>{_plan('codex idea')}</solution>", False, 1.0, meta

    monkeypatch.setattr(codex_module, "run_codex_ideation", prompt_aware_codex)

    (solution,), _, _ = strategy._generate_solution("problem", "main")
    assert solution == _plan("the winner")
    # Selector web is ON (user-directed 2026-07-27): selection verifies that
    # cited repos/models/datasets exist before a candidate can win.
    assert selector_calls == [
        {"web_search": True, "model": "gpt-5.6-sol", "effort": "xhigh"}
    ]
    assert not [p for is_sel, p in events["claude_prompts"] if is_sel]


# ---------------------------------------------------------------------------
# Return economics: campaign state + prompt contracts
# ---------------------------------------------------------------------------

def test_selector_prompt_carries_campaign_state(tmp_path, monkeypatch):
    strategy, events = make_ensemble_strategy(
        tmp_path, monkeypatch,
        ensemble=[dict(CODEX_MEMBER), dict(CLAUDE_MEMBER)],
        selector=dict(SELECTOR),
        claude_output=f"<solution>{_plan('claude idea')}</solution>",
        codex_output=f"<solution>{_plan('codex idea')}</solution>",
        selector_output=f"<solution>{_plan('winner')}</solution>",
    )
    strategy._generate_solution("problem", "main")
    selector_prompts = [p for is_sel, p in events["claude_prompts"] if is_sel]
    assert selector_prompts, "selector session never ran"
    assert "## Campaign state" in selector_prompts[0]
    assert "No scored experiments yet" in selector_prompts[0]


def test_campaign_state_brief_math_minimize():
    from kapso.execution.search_strategies.base import SearchNode

    strategy = GenericSearch.__new__(GenericSearch)
    strategy.harness = None
    strategy.problem_handler = SimpleNamespace(maximize_scoring=False)
    strategy.harness = None
    strategy.node_history = [
        SearchNode(node_id=0, branch_name="e0", score=2.7),
        SearchNode(node_id=1, branch_name="e1", score=2.6),   # improvement
        SearchNode(node_id=2, branch_name="e2", score=2.6),   # tie
        SearchNode(node_id=3, branch_name="e3", score=2.65),  # worse
        SearchNode(node_id=4, branch_name="e4", score=None),  # unscored: skipped
    ]
    brief = strategy._campaign_state_brief()
    assert "champion score: 2.6" in brief
    assert "consecutive experiments without strict improvement: 2" in brief
    assert "Scored experiments: 4" in brief


def test_return_economics_prompt_contracts():
    from kapso.core.prompt_loader import load_prompt

    selector = load_prompt(
        "execution/search_strategies/generic/prompts/ideation_selector.md"
    )
    assert "{{campaign_state}}" in selector
    assert "Expected RETURN against the bar" in selector
    assert "ZERO value while the champion is far from the bar" in selector

    addendum = load_prompt(
        "execution/search_strategies/generic/prompts/ideation_ensemble_addendum.md"
    )
    assert "highest-ceiling structural attack" in addendum
    assert "CEILING" in addendum
    assert "Return economics" in addendum
