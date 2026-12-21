"""Per-verb preflight: what THIS config actually needs, checked up front.

Every requirement is DERIVED from the active config, never hardcoded — an
all-codex config is never asked for `claude`, a `skip_merge=True` ingest is
never asked for Neo4j, and a `learn()` whose codify target is `local` is
never asked for `gcloud`. The same resolver serves two consumers:

  - the facade verbs, which run the static tier before doing any work, so
    a missing binary costs seconds instead of surfacing four hours into a
    crew session (onboarding E2E findings #1 and #5), and
  - `kapso doctor [verb]`, which renders the same rows and can add the
    live tier.

Two tiers, because they cost different amounts. STATIC is milliseconds —
a binary on PATH, a credential present, a port open, a git remote
reachable. LIVE spends one throwaway token per {cli, model} pair to prove
the account can actually serve it; it is config-gated
(`preflight.live_model_probe`) because it costs real quota.

Every failed row carries the config key that asked for it and one
copy-pasteable fix. That pairing is the point: "install claude" is not
actionable, "install claude — hosts.claude_code.model wants
claude-opus-5" is.
"""

import json
import os
import shutil
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from kapso.core.config import deep_merge, load_config
from kapso.core.roles import ROLES, SPEC_KEYS, deployment_role, resolve_members, resolve_optional, resolve_role, resolve_spec
from kapso.deployment.targets import AUTO, bundled_targets, probe_failure
from kapso.core.agent_manifest import load_agent_manifest
from kapso.core.api_endpoint import (
    openai_compatible_options,
    validate_api_base_url,
)
from kapso.gated_mcp.presets import user_setup_gaps
from kapso.knowledge_base.search.factory import KnowledgeSearchFactory
from kapso.learning.bank_remote import bank_origin, bank_remote_error

# The packaged platform config is the single source for preflight's own
# defaults (Rule 1) — a user config that predates the `preflight:` block
# inherits them rather than a duplicated literal.

# Agent types that run as an external CLI binary. Everything else in the
# manifest is a Python SDK adapter, whose requirement is the package its
# install_command names — surfaced from the manifest, not invented here.
# Google credentials are found by google-auth inside the Vertex bridge, never
# read by Kapso; the doctor only checks that one of its sources is present:
# the gcloud application-default login, a key file it is pointed at, or the
# service account of a Compute Engine machine (google-auth's own GCE test).
ADC_PATH = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
GCE_PRODUCT_NAME_PATH = Path("/sys/class/dmi/id/product_name")


def google_credentials_present() -> bool:
    key_file = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    on_gce = (
        GCE_PRODUCT_NAME_PATH.is_file()
        and GCE_PRODUCT_NAME_PATH.read_text().strip() == "Google Compute Engine"
    )
    return ADC_PATH.is_file() or bool(key_file and Path(key_file).is_file()) or on_gce

CLI_BINARIES = {
    "claude_code": "claude",
    "oss_claude_code": "claude",
    "vertex_claude_code": "claude",
    "codex": "codex",
}

VERBS = ("build", "learn", "deploy", "experience")


# =============================================================================
# RECORDS
# =============================================================================

@dataclass(frozen=True)
class Requirement:
    """One thing the active config needs, and how to get it.

    `origin` names the config key (or call argument) that asked for it —
    without that, a failed row tells the user what is missing but not why
    Kapso wants it. `required=False` rows are advisory: the run proceeds
    degraded, which is what a `gate_failure_policy: warn` gate does.
    """

    label: str
    ok: bool
    fix: str
    origin: str
    required: bool = True
    detail: str = ""


@dataclass(frozen=True)
class SessionSpec:
    """One coding-agent session the config can spawn."""

    cli: str
    model: str
    origin: str
    auth_mode: str = "auto"
    agent_specific: Dict[str, Any] = field(default_factory=dict)
    inference: bool = False


class PreflightError(RuntimeError):
    """Raised when a verb's required checks fail. The message IS the
    rendered report — the caller prints nothing extra."""

    def __init__(self, verb: str, requirements: Sequence[Requirement]):
        self.verb = verb
        self.requirements = tuple(requirements)
        super().__init__(render(verb, requirements))


# =============================================================================
# PROBES — each returns a plain bool, never raises for the "absent" case
# =============================================================================

def default_preflight_config() -> Dict[str, Any]:
    """The platform `preflight:` block from the packaged config."""
    return load_config()["preflight"]


def preflight_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """The active preflight settings: the caller's `preflight:` block over
    the packaged defaults, so a config written before the block existed
    still gets the shipped behaviour."""
    return {**default_preflight_config(), **(config.get("preflight") or {})}


def port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    """connect_ex, not connect: a closed port is an ordinary answer here,
    not an exception to swallow (Rule 2)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def claude_logged_in() -> bool:
    """A stored Claude CLI login, or the OAuth token in the environment."""
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return True
    if shutil.which("claude") is None:
        return False
    result = subprocess.run(
        ["claude", "auth", "status"], capture_output=True, text=True, timeout=15,
    )
    if result.returncode != 0:
        return False
    # A zero exit with unparseable output is a real anomaly — let it raise.
    return bool(json.loads(result.stdout).get("loggedIn"))


def codex_authenticated() -> bool:
    """The ChatGPT login on disk, or an API key in the environment."""
    if os.environ.get("CODEX_API_KEY"):
        return True
    return (Path.home() / ".codex" / "auth.json").is_file()


def probe_model_access(cli_name: str, model: str) -> Tuple[bool, str]:
    """One-token live probe: can this CLI actually serve this model on the
    current subscription? Returns (ok, the CLI's own answer when not) — a
    revoked login or a model the plan does not include fails here in seconds
    instead of deep inside a crew session (onboarding E2E finding #5). A
    usage cap on a model the login can serve is invisible to one token."""
    prompt = "Reply with exactly: ok"
    if cli_name in ("claude_code", "oss_claude_code"):
        cmd = ["claude", "-p", "--model", model, prompt]
    else:
        # --skip-git-repo-check: codex refuses untrusted (non-git) CWDs,
        # and preflight runs wherever the user is; a read-only one-token
        # probe needs no trust. stdin closed — codex reads a non-tty
        # stdin as extra prompt input. (Both caught by the live smoke.)
        cmd = ["codex", "exec", "--model", model, "--sandbox", "read-only",
               "--skip-git-repo-check", prompt]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                            stdin=subprocess.DEVNULL)
    if result.returncode == 0:
        return True, ""
    # stdout's first line carries claude's cap message; codex prefixes
    # stderr with noise, so its real reason is the LAST line.
    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    stderr_lines = [line for line in result.stderr.splitlines() if line.strip()]
    if stdout_lines:
        return False, stdout_lines[0]
    if stderr_lines:
        return False, stderr_lines[-1]
    return False, f"exit {result.returncode}"


# =============================================================================
# CONFIG -> SESSIONS
# =============================================================================

def session_specs(
    node: Any, prefix: str = "", *, inference: bool = False,
) -> List[SessionSpec]:
    """Every coding-agent session the given config subtree can spawn.

    A model key (`model` or `*_model`) names the session; the CLI that runs
    it resolves from, in order: an explicit `cli` sibling, a `type`
    sibling naming a known agent, or the model-name prefix (claude-* runs
    on the claude CLI, everything else on codex). Embedding models are not
    sessions — their check is the OPENAI_API_KEY row. The build's own
    sessions do not walk this: they are roles (build_session_specs).
    """
    manifest = load_agent_manifest()["agents"]
    specs: List[SessionSpec] = []

    def resolve_cli(block: Dict[str, Any], key: str, model_name: str) -> str:
        if block.get("cli"):
            return str(block["cli"])
        # A block may name its CLI as `type`; guard against unrelated
        # `type` keys (search_strategy.type is a strategy name, not an agent).
        block_type = block.get("type")
        if isinstance(block_type, str) and block_type.lower() in manifest:
            return block_type.lower()
        return "claude_code" if model_name.startswith("claude") else "codex"

    def resolve_auth_mode(block: Dict[str, Any]) -> str:
        agent_specific = block.get("agent_specific")
        if isinstance(agent_specific, dict) and agent_specific.get("auth_mode"):
            return str(agent_specific["auth_mode"])
        return str(block.get("auth_mode") or "auto")

    def walk(current: Any, path: str) -> None:
        if isinstance(current, dict):
            blocked = set()
            if not inference:
                for selector in ("cli", "type"):
                    name = current.get(selector)
                    info = manifest.get(name.lower(), {}) if isinstance(
                        name, str
                    ) else {}
                    if info.get("inference_only"):
                        blocked.add(name.lower())
                        specs.append(SessionSpec(
                            cli=name.lower(),
                            model=str(current.get("model") or ""),
                            origin=f"{path}.{selector} = {name}",
                        ))
            for key, value in current.items():
                child = f"{path}.{key}" if path else key
                if key == "model" or key.endswith("_model"):
                    if isinstance(value, str) and value:
                        cli = resolve_cli(current, key, value).lower()
                        if cli in blocked:
                            continue
                        specs.append(
                            SessionSpec(
                                cli=cli,
                                model=value,
                                origin=f"{child} = {value}",
                                auth_mode=resolve_auth_mode(current),
                                agent_specific=dict(
                                    current.get("agent_specific") or {}
                                ),
                                inference=inference,
                            )
                        )
                    continue
                walk(value, child)
        elif isinstance(current, list):
            for index, item in enumerate(current):
                walk(item, f"{path}[{index}]")

    walk(node, prefix)
    return specs


def summarize_origins(specs: Sequence[SessionSpec]) -> str:
    """What asked for this, in one readable line. Six config keys all naming
    claude-opus-5 is a wall of near-identical text; "the first key (+5 more)
    = claude-opus-5" says the same thing and can be acted on."""
    by_model: Dict[str, List[str]] = {}
    for spec in specs:
        by_model.setdefault(spec.model, []).append(spec.origin.split(" = ")[0])
    parts = []
    for model, keys in by_model.items():
        unique = list(dict.fromkeys(keys))
        extra = f" (+{len(unique) - 1} more)" if len(unique) > 1 else ""
        parts.append(f"{unique[0]}{extra} = {model}")
    return "; ".join(parts)


def cli_requirements(specs: Sequence[SessionSpec]) -> List[Requirement]:
    """The binaries and credentials the given sessions need — one row per
    distinct requirement, listing every config key that wants it."""
    manifest = load_agent_manifest()["agents"]
    by_cli: Dict[str, List[SessionSpec]] = {}
    requirements: List[Requirement] = []
    for spec in specs:
        if (
            manifest.get(spec.cli.lower(), {}).get("inference_only")
            and not spec.inference
        ):
            key = spec.origin.split(" = ")[0]
            requirements.append(Requirement(
                label=f"{key}: {spec.cli} is inference-only",
                ok=False,
                fix=f"select a coding-capable agent at {key}; "
                    f"use {spec.cli} only under inference.default or "
                    "inference.roles",
                origin=spec.origin,
            ))
            continue
        by_cli.setdefault(spec.cli, []).append(spec)

    if not by_cli:
        return requirements

    binaries = {
        CLI_BINARIES[cli] for cli in by_cli if cli in CLI_BINARIES
    }
    if binaries & {"claude", "codex"}:
        requirements.append(Requirement(
            label="node",
            ok=shutil.which("node") is not None,
            fix="install Node.js from https://nodejs.org — the agent CLIs ship via npm",
            origin="required by every claude/codex session below",
        ))

    for cli, cli_specs in sorted(by_cli.items()):
        origin = summarize_origins(cli_specs)
        info = manifest.get(cli, {})
        install = info.get("install_command") or f"install the {cli} agent"

        binary = CLI_BINARIES.get(cli)
        if binary is None:
            # An SDK adapter: its requirement is the package, plus whatever
            # credentials the manifest declares.
            requirements.append(Requirement(
                label=f"{cli} agent installed",
                ok=False if not info else True,
                fix=install,
                origin=origin,
            ))
            credentials = {}
            for session in cli_specs:
                names = info.get("env_vars") or []
                endpoint = ""
                if cli == "openai_compatible":
                    options = openai_compatible_options(session.agent_specific)
                    endpoint = validate_api_base_url(options["base_url"])
                    key_env = options["api_key_env"]
                    if not isinstance(key_env, str) or not key_env.strip():
                        raise ValueError(
                            "api_key_env must name an environment variable"
                        )
                    names = (
                        []
                        if options["allow_missing_api_key"]
                        else [key_env.strip()]
                    )
                for name in names:
                    credentials.setdefault((name, endpoint), []).append(
                        session
                    )
            for (name, endpoint), sessions in credentials.items():
                requirements.append(
                    Requirement(
                        label=f"{name} ({endpoint})" if endpoint else name,
                        ok=bool(os.environ.get(name)),
                        fix=f"add {name}=... to .env in this directory",
                        origin=summarize_origins(sessions),
                    )
                )
            continue

        present = shutil.which(binary) is not None
        requirements.append(Requirement(
            label=f"{binary} CLI",
            ok=present,
            fix=install,
            origin=origin,
        ))
        if not present:
            continue

        requirements.extend(_auth_requirements(cli, cli_specs, origin))

    return requirements


def _auth_requirements(
    cli: str, specs: Sequence[SessionSpec], origin: str,
) -> List[Requirement]:
    """The credential a CLI needs, which depends on how the config asked
    it to authenticate — `auth_mode: api_key` wants a key in the
    environment, `oauth` wants the CLI's own stored login, `auto` takes
    either."""
    if cli == "codex":
        return [Requirement(
            label="codex authenticated",
            ok=codex_authenticated(),
            fix="codex login   (or set CODEX_API_KEY in .env)",
            origin=origin,
        )]

    if cli == "vertex_claude_code":
        projects = {
            spec.agent_specific.get("vertex_project") for spec in specs
        }
        return [
            Requirement(
                label="litellm",
                ok=shutil.which("litellm") is not None,
                fix="pip install 'litellm[proxy]>=1.103' google-cloud-aiplatform in "
                    "its own venv, on PATH   (the local bridge that speaks Anthropic "
                    "to the CLI and Vertex to Google)",
                origin=origin,
            ),
            Requirement(
                label="Google credentials",
                ok=google_credentials_present(),
                fix="gcloud auth application-default login   (or run on a "
                    "Compute Engine machine whose service account may use "
                    "Vertex AI)",
                origin=origin,
            ),
            Requirement(
                label="agent_specific.vertex_project",
                ok=all(isinstance(p, str) and p.strip() for p in projects),
                fix="set agent_specific.vertex_project to the Google Cloud "
                    "project billed for the model",
                origin=origin,
            ),
        ]

    if cli not in ("claude_code", "oss_claude_code"):
        return []

    modes = {spec.auth_mode for spec in specs}
    if modes == {"api_key"}:
        return [Requirement(
            label="ANTHROPIC_API_KEY",
            ok=bool(os.environ.get("ANTHROPIC_API_KEY")),
            fix="add ANTHROPIC_API_KEY=sk-ant-... to .env in this directory",
            origin=f"{origin}  (auth_mode: api_key)",
        )]

    logged_in = claude_logged_in()
    ok = logged_in or (
        "api_key" in modes or "auto" in modes
    ) and bool(os.environ.get("ANTHROPIC_API_KEY"))
    return [Requirement(
        label="claude authenticated",
        ok=bool(ok),
        fix="claude auth login   (or set CLAUDE_CODE_OAUTH_TOKEN in .env)",
        origin=origin,
    )]


def _embedding_requirement(origin: str, params=None) -> Requirement:
    endpoint = validate_api_base_url(
        (params or {}).get(
            "embedding_base_url", openai_compatible_options()["base_url"]
        )
    )
    return Requirement(
        label=f"OPENAI_API_KEY (embeddings: {endpoint})",
        ok=bool(os.environ.get("OPENAI_API_KEY")),
        fix="add OPENAI_API_KEY=sk-... to .env in this directory",
        origin=origin,
    )


def _kg_backend_requirements(origin: str, search_config=None) -> List[Requirement]:
    """The two stores a knowledge-graph read or write touches, at the
    endpoints the config names (knowledge_search params over the shipped
    defaults, the preset in between), and the Neo4j password the
    connection takes, which has no default."""
    search_config = search_config or {}
    params = KnowledgeSearchFactory.get_defaults("kg_graph_search")
    if search_config.get("preset"):
        params.update(KnowledgeSearchFactory.get_preset_params("kg_graph_search", search_config["preset"]))
    params.update(search_config.get("params") or {})
    weaviate = urlparse(params["weaviate_url"])
    neo4j = urlparse(params["neo4j_uri"])
    return [
        Requirement(
            label=f"Weaviate ({weaviate.hostname}:{weaviate.port})",
            ok=port_open(weaviate.hostname, weaviate.port),
            fix="bash scripts/start_infra.sh   (starts Weaviate + Neo4j in docker)",
            origin=origin,
        ),
        Requirement(
            label=f"Neo4j ({neo4j.hostname}:{neo4j.port})",
            ok=port_open(neo4j.hostname, neo4j.port),
            fix="bash scripts/start_infra.sh   (starts Weaviate + Neo4j in docker)",
            origin=origin,
        ),
        Requirement(
            label="NEO4J_PASSWORD",
            ok=bool(os.environ.get("NEO4J_PASSWORD")),
            fix="add NEO4J_PASSWORD=... to .env in this directory   (the password Neo4j was started with)",
            origin=origin,
        ),
    ]


def _git_requirement(origin: str) -> Requirement:
    return Requirement(
        label="git",
        ok=shutil.which("git") is not None,
        fix="install git: https://git-scm.com/downloads",
        origin=origin,
    )


# =============================================================================
# PER-VERB REQUIREMENTS
# =============================================================================

def research_requirements(config: Dict[str, Any]) -> List[Requirement]:
    """`add_experience(research=)` runs one web-search session — the
    `inference` block's default spec with the `research` role's overrides
    on top."""
    inference = config.get("inference") or {}
    spec = deep_merge(
        inference.get("default") or {},
        (inference.get("roles") or {}).get("research") or {},
    )
    if not spec.get("model"):
        return []
    requirements = cli_requirements(
        [
            SessionSpec(
                cli=str(spec.get("cli") or "codex"),
                model=str(spec["model"]),
                origin=f"inference.roles.research = {spec['model']}",
                inference=True,
                auth_mode=str(spec.get("auth_mode") or "auto"),
                agent_specific=dict(spec.get("agent_specific") or {}),
            )
        ]
    )
    if spec.get("cli") == "openai_compatible":
        requirements.append(
            Requirement(
                label="research agent supports web search",
                ok=False,
                fix="set inference.roles.research.cli to a "
                    "web-capable CLI agent",
                origin="add_experience(research=) requires live web search",
            )
        )
    return requirements


def index_store_requirements(config: Dict[str, Any], embeds: str, stores: str) -> List[Requirement]:
    """What reading or writing an index's pages needs: the embeddings key
    and both graph stores, at the endpoints the config names. `embeds` and
    `stores` say why, for the report."""
    return [
        _embedding_requirement(embeds, config["knowledge_search"]["params"]),
        *_kg_backend_requirements(stores, config["knowledge_search"]),
    ]


def experience_requirements(
    config: Dict[str, Any],
    *,
    research: bool = False,
    publish_workflows: Optional[bool] = None,
    search: bool = False,
) -> List[Requirement]:
    """With `search=True` (`search_experience` on an ingested index) the
    embeddings key, both graph stores and the reranker's session. Otherwise
    `add_experience(repo=|research=)` ingests a corpus into an index:
    the ingestor and merger sessions, git for the clone, the embeddings
    key and both graph stores the index is written into; with
    `research=True` the web-search session too. Publishing the extracted
    workflows as repositories (`learner.ingestor.publish_workflows`)
    needs the token `gh` reads."""
    if search:
        specs = inference_role_specs(config, ["kg_rerank"])
        return host_model_requirements(specs) + cli_requirements(specs) + index_store_requirements(
            config, "the query is embedded", "the index's pages are read from the graph stores",
        )
    learner = config["learner"]
    prefix = "learner"

    specs = session_specs(learner.get("ingestor") or {}, f"{prefix}.ingestor")
    specs += session_specs(learner.get("merger") or {}, f"{prefix}.merger")

    requirements = research_requirements(config) if research else []
    requirements += cli_requirements(specs)
    requirements.append(_git_requirement(
        "ingesting a repository clones it"
    ))
    ingestor = learner.get("ingestor") or {}
    if publish_workflows is None:
        publish_workflows = bool(ingestor.get("publish_workflows"))
    if publish_workflows:
        requirements.append(Requirement(
            label="GH_TOKEN",
            ok=bool(os.environ.get("GH_TOKEN")),
            fix="add GH_TOKEN=ghp_... to .env: the workflow-repo builder's gh "
                "reads it, and without it gh would publish under whatever "
                "account is logged in",
            origin=f"{prefix}.ingestor.publish_workflows",
        ))
    requirements.extend(index_store_requirements(
        config, "the index embeds every page", "the index is written into the graph stores",
    ))
    return requirements


def build_params(config: Dict[str, Any], coding_agent: Optional[str]) -> Dict[str, Any]:
    """The strategy's parameters as a build resolves them: the config's
    block with `--coding-agent` as the host."""
    params = dict(config["search_strategy"]["params"])
    if coding_agent:
        params["host"] = coding_agent
    return params


def build_session_specs(config: Dict[str, Any], params: Dict[str, Any]) -> List[SessionSpec]:
    """The sessions a build runs, from the roles over the hosts table
    (kapso.core.roles): the three roles, the ensemble's members, the
    selector, the lens planner, and the evaluation maintainer when the
    config names one. The same resolver the campaign runs, so the doctor
    never names a session a build would not run."""
    hosts = config["hosts"]
    specs: List[SessionSpec] = []

    def add(role, origin: str) -> None:
        specs.append(SessionSpec(
            cli=role.cli,
            model=role.model,
            origin=f"{origin} = {role.cli}:{role.model}",
            auth_mode=str(role.settings.get("auth_mode") or "auto"),
            agent_specific=dict(role.settings),
        ))

    ideation = params["ideation"]
    for name in ROLES:
        if name == "ideation" and ideation["ensemble"]:
            # The members' sessions replace the role's own; its host is
            # not asked for.
            continue
        add(resolve_role(hosts, params, name), f"search_strategy.params.{name}")
    for index, member in enumerate(resolve_members(hosts, params, ideation["ensemble"]) or []):
        add(member, f"search_strategy.params.ideation.ensemble[{index}]")
    for key in ("selector", "lens_planner"):
        spec = resolve_optional(hosts, params, ideation[key], name=key)
        if spec is not None:
            add(spec, f"search_strategy.params.ideation.{key}")
    maintainer = config["evaluation_maintainer"]
    if maintainer["enabled"]:
        add(
            resolve_spec(
                hosts, params["host"], {key: maintainer[key] for key in SPEC_KEYS if key in maintainer},
                name="evaluation_maintainer", origin="evaluation_maintainer",
            ),
            "evaluation_maintainer",
        )
    return specs


# The model family an adapter serves (`serves` in agents.yaml): the
# `claude` family is the `claude-*` models, the `openai` family everything
# but them; `any` is not checked statically (the live tier probes it).
CLAUDE_MODEL_PREFIX = "claude-"


def host_model_requirements(specs: Sequence[SessionSpec]) -> List[Requirement]:
    """One row per distinct host-and-model pair a build asks for, failed
    when the adapter's family cannot serve the model (a Claude model on
    the codex CLI is refused by a ChatGPT login, found at the first
    session otherwise)."""
    manifest = load_agent_manifest()["agents"]
    pairs: Dict[Tuple[str, str], List[str]] = {}
    for spec in specs:
        pairs.setdefault((spec.cli, spec.model), []).append(spec.origin.split(" = ")[0])
    requirements = []
    for (cli, model), origins in sorted(pairs.items()):
        family = (manifest.get(cli) or {}).get("serves", "any")
        is_claude_model = model.startswith(CLAUDE_MODEL_PREFIX)
        if family == "claude":
            ok = is_claude_model
        elif family == "openai":
            ok = not is_claude_model
        else:
            continue
        requirements.append(Requirement(
            label=f"{cli} is asked for {model}",
            ok=ok,
            fix=(
                f"name a model {cli} serves for {', '.join(dict.fromkeys(origins))}, "
                f"or the host's own in hosts.{cli}.model"
            ),
            origin="; ".join(dict.fromkeys(origins)),
            detail="" if ok else f"{cli} cannot serve {model}",
        ))
    return requirements


def inference_role_specs(config: Dict[str, Any], roles: Sequence[str]) -> List[SessionSpec]:
    """The engine's own inference sessions for `roles`, each its
    `inference.roles` entry over `inference.default`."""
    inference = config.get("inference") or {}
    specs: List[SessionSpec] = []
    for role in roles:
        role_spec = deep_merge(
            inference.get("default") or {},
            (inference.get("roles") or {}).get(role) or {},
        )
        specs.extend(session_specs(role_spec, f"inference.roles.{role}", inference=True))
    return specs


def build_requirements(
    config: Dict[str, Any],
    *,
    coding_agent: Optional[str] = None,
    index: Optional[str] = None,
) -> List[Requirement]:
    """`build()` runs a campaign: ideation, implementation, evaluation and
    feedback sessions, plus whatever MCP gates the strategy names. `index`
    is the name of a loaded index, whose search needs the embeddings key
    and the graph stores; a bank a build loads is read from its home and
    needs nothing of this machine."""
    params = build_params(config, coding_agent)
    specs = build_session_specs(config, params)

    roles = ["commit_message", "repo_memory"]
    if index:
        roles.extend(["kg_rerank", "kg_navigate"])
    specs.extend(inference_role_specs(config, roles))

    requirements = host_model_requirements(specs) + cli_requirements(specs)
    requirements.append(_git_requirement(
        "the campaign workspace is a git repository"
    ))
    requirements.extend(_gate_requirements(params))
    # Found at launch, not when the build ends hours later.
    notify = config["notify"]
    if notify["events"] and notify["command"] is not None:
        requirements.append(Requirement(
            label=f"notify command {notify['command'][0]}",
            ok=shutil.which(os.path.expanduser(notify["command"][0])) is not None,
            fix="install it, or name an executable on PATH or by its absolute path in notify.command",
            origin="notify.command",
        ))
    # The key is needed exactly when something will embed: the experiment
    # store when `models.embedding` names a model, and knowledge search
    # when an index is served.
    embedding_model = config["models"]["embedding"]
    embedding_uses = []
    if embedding_model:
        embedding_uses.append(
            f"the experiment store embeds every node's solution "
            f"(models.embedding = {embedding_model})"
        )
    if index:
        embedding_uses.append(f"the search over the loaded index `{index}`")
    if embedding_uses:
        requirements.append(_embedding_requirement(
            "; ".join(embedding_uses),
            config["knowledge_search"]["params"],
        ))
    if index:
        requirements.extend(_kg_backend_requirements(
            f"the search over the loaded index `{index}`",
            config["knowledge_search"],
        ))

    return requirements


def _gate_requirements(params: Dict[str, Any]) -> List[Requirement]:
    """The MCP gates the strategy names, checked through the gate
    resolver that the campaign itself uses. Whether a missing gate BLOCKS
    is the config's own call: `gate_failure_policy: error` makes it
    required, `warn`/`skip` leave it advisory."""
    gates = list(dict.fromkeys(
        list(params["ideation"]["gates"]) + list(params["implementation"]["gates"])
    ))
    if not gates:
        return []
    policy = str(params.get("gate_failure_policy") or "warn").strip().lower()
    # The same gap list the campaign banner prints; decide required-ness
    # here, so a policy of `error` yields a readable row rather than a
    # bare capability raise. Under `warn`/`skip` the [warn] mark already
    # says the campaign proceeds, so only `error` — where the user may
    # want to downgrade the policy instead — earns an extra clause.
    requirements = []
    for gate_name, remedy, missing_env in user_setup_gaps(gates):
        if policy == "error":
            fix = f"{remedy} — or set gate_failure_policy: warn to run without it"
        else:
            fix = remedy
        requirements.append(Requirement(
            label=f"MCP gate '{gate_name}'",
            ok=False,
            fix=fix,
            origin="search_strategy.params gates",
            required=policy == "error",
            detail=f"missing environment: {', '.join(missing_env)}",
        ))
    return requirements


def learn_requirements(
    config: Dict[str, Any],
    *,
    bank_home: Optional[Path] = None,
    push: Optional[bool] = None,
) -> List[Requirement]:
    """`learn()` runs four crews — mining, grading, the update crew, and
    (when a procedure is codified) the codify run. The grading crew is
    deliberately cross-model, so a default config genuinely needs both
    CLIs here even though a web-search session needs one."""
    learning = config.get("learning") or {}

    specs = session_specs(learning.get("mining") or {}, "learning.mining")
    specs += session_specs(
        (learning.get("graders") or {}).get("crew") or {}, "learning.graders.crew"
    )
    specs += session_specs(learning.get("update_crew") or {}, "learning.update_crew")

    codify = learning.get("codify") or {}
    specs += session_specs(
        {k: codify[k] for k in ("implementor", "judge") if k in codify},
        "learning.codify",
    )

    requirements = cli_requirements(specs)
    requirements.append(_git_requirement(
        "every bank update clones and pushes the bank repo"
    ))

    if str(codify.get("target") or "") == "gcp_ephemeral":
        requirements.append(Requirement(
            label="gcloud CLI",
            ok=shutil.which("gcloud") is not None,
            fix="install gcloud (https://cloud.google.com/sdk/docs/install) "
                "and run `gcloud auth login`, or set "
                "learning.codify.target: local to evaluate on this machine",
            origin="learning.codify.target: gcp_ephemeral",
            required=False,
        ))

    requirements.extend(_bank_push_requirements(bank_home, push))
    return requirements


def _bank_push_requirements(
    bank_home: Optional[Path], push: Optional[bool],
) -> List[Requirement]:
    """The bank's share remote, verified before the crews start rather
    than after them (onboarding E2E finding #1: auth problems then cost
    seconds at the start, never hours at the end)."""
    if bank_home is None or not Path(bank_home).exists():
        return []
    origin_url = bank_origin(Path(bank_home))
    if not origin_url:
        if push:
            return [Requirement(
                label="bank origin remote",
                ok=False,
                fix="kapso experience share <url>",
                origin="push=True was requested",
            )]
        if push is None:
            # No caller decision — the doctor's view. Local-only is a valid
            # state, so this nudges rather than fails; learn() itself passes
            # a resolved bool and never reaches here, which keeps the nudge
            # out of every run's output.
            return [Requirement(
                label="bank remote (sharing)",
                ok=False,
                fix="kapso experience share <url> — shares lessons across "
                    "machines and teammates",
                origin=f"{bank_home} has no origin remote — lessons stay local",
                required=False,
            )]
        return []
    if push is False:
        # An explicit push=False runs local-only, so an attached remote's
        # reachability is irrelevant — probing it here would block a run
        # that was never going to touch it.
        return []
    error = bank_remote_error(Path(bank_home), origin_url)
    return [Requirement(
        label=f"bank remote reachable ({origin_url})",
        ok=error is None,
        fix="fix git access (ssh key / gh auth / credential helper), or "
            f"detach it: git --git-dir {bank_home} remote remove origin",
        origin="the lesson is pushed here when learn() finishes",
        detail=error or "",
    )]


def deployment_session_spec(config: Dict[str, Any], coding_agent: Optional[str] = None) -> SessionSpec:
    """The deployment session as the doctor's rows and the live tier see it."""
    role = deployment_role(config, coding_agent)
    return SessionSpec(
        cli=role.cli, model=role.model, origin=f"deployment = {role.cli}:{role.model}",
        auth_mode=str(role.settings.get("auth_mode") or "auto"), agent_specific=dict(role.settings),
    )


def deploy_requirements(
    config: Dict[str, Any],
    *,
    target: Optional[str] = None,
    coding_agent: Optional[str] = None,
) -> List[Requirement]:
    """`deploy()` runs one session on the resolved host, then the target's
    scripts. The session's host row and its pairing always; then the
    target's tool: a named target's is required (and its probe, when its
    skill declares one: the docker daemon answering), `auto` asks for
    none (the session is told each target's readiness). `target=None` is
    the doctor's view, no call in flight: the configured target's tool is
    required when it names one, the other bundled targets' tools are
    advisory."""
    spec = deployment_session_spec(config, coding_agent)
    requirements = host_model_requirements([spec]) + cli_requirements([spec])
    tools = {skill.name: skill for skill in bundled_targets() if skill.requires}
    configured = config["deployment"]["target"]
    named = target if target is not None else configured
    if named != AUTO and named in tools:
        skill = tools[named]
        binary, fix = skill.requires["binary"], skill.requires["install"]
        present = shutil.which(binary) is not None
        origin = f"deploy(target={named!r})" if target is not None else f"deployment.target = {named}"
        requirements.append(Requirement(label=f"{binary} (deploy target)", ok=present, fix=fix, origin=origin))
        probe = skill.requires.get("probe")
        if probe is not None and present:
            failure = probe_failure(skill)
            requirements.append(Requirement(
                label=f"{binary}: `{probe['command']}` answers", ok=failure is None, fix=probe["fix"], origin=origin,
                detail=failure or "",
            ))
    if target is None:
        for name, skill in sorted(tools.items()):
            if name == named:
                continue
            requirements.append(Requirement(
                label=f"deploy target {name}", ok=shutil.which(skill.requires["binary"]) is not None, fix=skill.requires["install"],
                origin=f"only needed for kapso deploy --target {name}", required=False,
            ))
    return requirements


_BUILDERS = {
    "build": build_requirements,
    "learn": learn_requirements,
    "deploy": deploy_requirements,
    "experience": experience_requirements,
}


def configured_bank_home(config: Dict[str, Any]) -> Optional[Path]:
    """The bank home the config names, if any. The doctor resolves it from
    the config it was handed — never from the packaged default, which is
    how `--config` used to be ignored for the bank rows."""
    local_path = (
        ((config.get("learning") or {}).get("bank") or {}).get("local_path")
    )
    return Path(local_path).expanduser() if local_path else None


def requirements_for(
    verb: Optional[str], config: Dict[str, Any], **context: Any,
) -> List[Requirement]:
    """Static requirements for one verb, or — with `verb=None` — the union
    across all four, which is what a bare `kapso doctor` reports."""
    if verb is None:
        bank_home = configured_bank_home(config)
        merged: List[Requirement] = []
        for name in VERBS:
            merged.extend(
                _BUILDERS[name](config, bank_home=bank_home)
                if name == "learn"
                else _BUILDERS[name](config)
            )
        return dedupe(merged)
    if verb not in _BUILDERS:
        raise ValueError(
            f"unknown verb {verb!r}: expected one of {', '.join(VERBS)}"
        )
    return dedupe(_BUILDERS[verb](config, **context))


def dedupe(requirements: Sequence[Requirement]) -> List[Requirement]:
    """One row per label, keeping every origin that asked for it."""
    merged: Dict[str, Requirement] = {}
    for item in requirements:
        seen = merged.get(item.label)
        if seen is None:
            merged[item.label] = item
            continue
        origins = dict.fromkeys(seen.origin.split("; ") + item.origin.split("; "))
        merged[item.label] = Requirement(
            label=seen.label,
            ok=seen.ok and item.ok,
            fix=seen.fix,
            origin="; ".join(origins),
            required=seen.required or item.required,
            detail=seen.detail or item.detail,
        )
    return list(merged.values())


def live_model_requirements(
    verb: Optional[str], config: Dict[str, Any], **context: Any,
) -> List[Requirement]:
    """The live tier: one throwaway token per distinct {cli, model} pair
    the verb can spawn. Pairs whose CLI is missing are skipped — the
    static tier already reported that."""
    specs = _specs_for(verb, config, **context)
    probed: Dict[Tuple[str, str], List[str]] = {}
    for spec in specs:
        probed.setdefault((spec.cli, spec.model), []).append(spec.origin)

    requirements = []
    for (cli, model), origins in sorted(probed.items()):
        binary = CLI_BINARIES.get(cli)
        if binary is None or shutil.which(binary) is None:
            continue
        if cli == "vertex_claude_code":
            # A probe would need the bridge up; the static rows (litellm,
            # the credential file, the project) are its readiness check.
            continue
        ok, detail = probe_model_access(cli, model)
        requirements.append(Requirement(
            label=f"{cli} can serve {model}",
            ok=ok,
            fix="copy the packaged config, change the model, and pass "
                "Kapso(config=...) — see README \"Choosing models\"",
            origin="; ".join(dict.fromkeys(origins)),
            detail=detail,
        ))
    return requirements


def _specs_for(
    verb: Optional[str], config: Dict[str, Any], **context: Any,
) -> List[SessionSpec]:
    """Every session spec a verb (or the whole config) can spawn. Built by
    re-walking the same subtrees the requirement builders use, so the live
    tier can never probe a model the static tier does not know about."""
    learning = config.get("learning") or {}
    inference = config.get("inference") or {}
    research_spec = {**(inference.get("default") or {}),
                     **((inference.get("roles") or {}).get("research") or {})}

    research_specs = (
        [SessionSpec(
            cli=str(research_spec.get("cli") or "codex"),
            model=str(research_spec["model"]),
            origin=f"inference.roles.research = {research_spec['model']}",
            inference=True,
        )] if research_spec.get("model") else []
    )
    per_verb: Dict[str, List[SessionSpec]] = {
        # Ingesting a corpus: the ingestor and merger sessions, and the
        # web-search session when a question is researched (the union a
        # bare doctor reports includes it); searching an index, the
        # reranker's session alone.
        "experience": (
            inference_role_specs(config, ["kg_rerank"]) if context.get("search")
            else session_specs(config["learner"], "learner")
            + (research_specs if verb is None or context.get("research") else [])
        ),
        "build": build_session_specs(config, build_params(config, context.get("coding_agent"))),
        "learn": (
            session_specs(learning.get("mining") or {}, "learning.mining")
            + session_specs(
                (learning.get("graders") or {}).get("crew") or {},
                "learning.graders.crew",
            )
            + session_specs(learning.get("update_crew") or {}, "learning.update_crew")
            + session_specs(
                {k: v for k, v in (learning.get("codify") or {}).items()
                 if k in ("implementor", "judge")},
                "learning.codify",
            )
        ),
        "deploy": [deployment_session_spec(config, context.get("coding_agent"))],
    }
    if verb is None:
        return [spec for name in VERBS for spec in per_verb[name]]
    return per_verb[verb]


# =============================================================================
# RENDER + ENFORCE
# =============================================================================

def render(verb: Optional[str], requirements: Sequence[Requirement]) -> str:
    """The report a user reads. Failed rows first, each with the config key
    that asked for it and one copy-pasteable fix."""
    scope = f"kapso {verb}" if verb else "kapso"
    failures = [item for item in requirements if not item.ok and item.required]
    advisories = [item for item in requirements if not item.ok and not item.required]

    if not failures and not advisories:
        return (f"{scope} — preflight passed "
                f"({len(requirements)} requirements checked)")

    lines = []
    if failures:
        lines.append(
            f"{scope} — preflight failed "
            f"({len(failures)} of {len(requirements)} requirements missing)"
        )
    else:
        lines.append(
            f"{scope} — preflight passed with {len(advisories)} advisory item(s)"
        )
    for item in failures + advisories:
        mark = "FAIL" if item.required else "warn"
        lines.append("")
        lines.append(f"  [{mark}] {item.label}")
        if item.detail:
            lines.append(f"         reason     {item.detail}")
        lines.append(f"         needed by  {item.origin}")
        if item.fix:
            lines.append(f"         fix        {item.fix}")
    if verb:
        lines.append("")
        lines.append(f"Full report: kapso doctor {verb}")
    return "\n".join(lines)


def run_preflight(
    verb: str, config: Dict[str, Any], **context: Any,
) -> List[Requirement]:
    """Check a verb's requirements before it does any work; raise
    PreflightError when a required one is missing. Advisory rows print
    once and the verb continues."""
    settings = preflight_settings(config)
    if not settings.get("enabled"):
        return []

    requirements = requirements_for(verb, config, **context)
    if settings.get("live_model_probe"):
        requirements = dedupe(
            requirements + live_model_requirements(verb, config, **context)
        )

    if any(not item.ok and item.required for item in requirements):
        raise PreflightError(verb, requirements)
    if any(not item.ok for item in requirements):
        print(render(verb, requirements))
    return requirements
