"""Versioned, atomic persistence for resumable evolution campaigns."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from kapso.execution.budget import ATTEMPT_WOULD_NOT_FIT, FINISHING_CUT
from kapso.execution.cost_estimator import normalize_cost_config


class RunCheckpointError(RuntimeError):
    """Base class for checkpoint validation and persistence failures."""


class RunCheckpointMissingError(RunCheckpointError):
    """Raised when strict resume cannot find a checkpoint."""


class RunCheckpointCorruptError(RunCheckpointError):
    """Raised when checkpoint JSON is malformed or structurally invalid."""


class RunCheckpointIncompatibleError(RunCheckpointError):
    """Raised when a checkpoint does not match the requested campaign."""


class RunCheckpointExistsError(RunCheckpointIncompatibleError):
    """A fresh build requested a workspace owned by an existing checkpoint."""


class RunCheckpointCompletedError(RunCheckpointError):
    """Raised when attempting to resume a completed campaign."""


def goal_hash(goal: str) -> str:
    """Return a stable hash for an exact campaign goal."""
    return hashlib.sha256((goal or "").encode("utf-8")).hexdigest()


def config_fingerprint(config: Dict[str, Any]) -> str:
    """Return a stable hash for JSON-like strategy configuration."""
    encoded = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class RunCheckpoint:
    """Complete state required to continue an evolution campaign."""

    schema_version: int
    strategy_type: str
    goal: str
    goal_hash: str
    config_fingerprint: str
    status: str
    completed_iterations: int
    cumulative_cost: float
    current_feedback: Optional[str]
    strategy_state: Dict[str, Any]
    # v2: the durable clock and attributed spend. A campaign's elapsed time
    # is prior slices plus the live one; budget stops record why in last_stop
    # and stay status="running" — only goal achievement completes a campaign.
    elapsed_seconds: float = 0.0
    cost_by_component: Dict[str, float] = field(default_factory=dict)
    last_stop: Optional[str] = None
    # v3: the platform cost policy, so a resume rejects a changed estimator,
    # cap or budget by name, and the problem's scoring direction, which the
    # MCP history process reads to rank as the campaign does. Earlier
    # schemas are not migrated (Rule 7).
    cost_config: Dict[str, Any] = field(default_factory=normalize_cost_config)
    maximize_scoring: bool = True
    # v4: the harness identity a build ran with (name, version, hash,
    # source), so a resume refuses a changed harness by name, and the
    # harness setup session's record (done, the prepared resources) so a
    # crash after it does not repeat it. Both None without a harness.
    harness: Optional[Dict[str, str]] = None
    harness_setup: Optional[Dict[str, Any]] = None
    # v5: what the campaign is served (the experience package's records:
    # reference, kind, resolved, head, provenance, scope per source), so a
    # resume re-pins each source at the recorded head and scope. Empty
    # when nothing is loaded.
    experience: List[Dict[str, Any]] = field(default_factory=list)
    # v7: evaluation change requests filed so far. max_change_requests caps
    # the campaign, and each request buys a maintainer session and possibly a
    # bridge evaluation, so the count has to outlive the process.
    change_requests_filed: int = 0

    SCHEMA_VERSION = 7
    VALID_STATUSES = {"running", "completed"}
    # waiting_for_user: the campaign paused for a reply in the inbox
    # (docs/research/evolve-hub-design.md v4); a resume continues the
    # session that asked once the reply is in.
    VALID_LAST_STOPS = {
        "time_budget", "cost_budget", ATTEMPT_WOULD_NOT_FIT, FINISHING_CUT,
        "waiting_for_user", "cost_budget_exhausted",
    }

    @classmethod
    def create(
        cls,
        *,
        strategy_type: str,
        goal: str,
        config_fingerprint: str,
        status: str,
        completed_iterations: int,
        cumulative_cost: float,
        current_feedback: Optional[str],
        strategy_state: Dict[str, Any],
        elapsed_seconds: float = 0.0,
        cost_by_component: Optional[Dict[str, float]] = None,
        last_stop: Optional[str] = None,
        cost_config: Optional[Dict[str, Any]] = None,
        maximize_scoring: bool = True,
        harness: Optional[Dict[str, str]] = None,
        harness_setup: Optional[Dict[str, Any]] = None,
        experience: Optional[List[Dict[str, Any]]] = None,
        change_requests_filed: int = 0,
    ) -> "RunCheckpoint":
        checkpoint = cls(
            schema_version=cls.SCHEMA_VERSION,
            strategy_type=strategy_type,
            goal=goal,
            goal_hash=goal_hash(goal),
            config_fingerprint=config_fingerprint,
            status=status,
            completed_iterations=completed_iterations,
            cumulative_cost=cumulative_cost,
            current_feedback=current_feedback,
            strategy_state=strategy_state,
            elapsed_seconds=elapsed_seconds,
            cost_by_component=dict(cost_by_component or {}),
            last_stop=last_stop,
            cost_config=normalize_cost_config(cost_config),
            maximize_scoring=maximize_scoring,
            harness=dict(harness) if harness is not None else None,
            harness_setup=dict(harness_setup) if harness_setup is not None else None,
            experience=[dict(source) for source in experience or []],
            change_requests_filed=change_requests_filed,
        )
        checkpoint.validate_structure()
        return checkpoint

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunCheckpoint":
        if not isinstance(data, dict):
            raise RunCheckpointCorruptError(
                "Run checkpoint must contain a JSON object"
            )

        # Reject other schema versions before field checks so an earlier
        # file gets the clear story: pre-release formats are not migrated
        # (CLAUDE.md Rule 7) — start a fresh campaign.
        version = data.get("schema_version")
        if version != cls.SCHEMA_VERSION:
            raise RunCheckpointIncompatibleError(
                f"Unsupported run checkpoint schema version {version!r}; "
                f"expected {cls.SCHEMA_VERSION}. Pre-release checkpoint "
                "formats are not migrated — start a fresh campaign."
            )

        required = {
            "schema_version",
            "strategy_type",
            "goal",
            "goal_hash",
            "config_fingerprint",
            "status",
            "completed_iterations",
            "cumulative_cost",
            "current_feedback",
            "strategy_state",
            "elapsed_seconds",
            "cost_by_component",
            "last_stop",
            "cost_config",
            "maximize_scoring",
            "harness",
            "harness_setup",
            "experience",
            "change_requests_filed",
        }
        missing = sorted(required - set(data))
        if missing:
            raise RunCheckpointCorruptError(
                f"Run checkpoint is missing fields: {', '.join(missing)}"
            )

        checkpoint = cls(**{key: data[key] for key in required})
        checkpoint.validate_structure()
        return checkpoint

    def validate_structure(self) -> None:
        if not isinstance(self.cost_config, dict):
            raise RunCheckpointCorruptError("Run checkpoint cost_config must be an object")
        if self.harness is not None and (
            not isinstance(self.harness, dict)
            or set(self.harness) != {"name", "version", "hash", "source"}
            or not all(isinstance(value, str) for value in self.harness.values())
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint harness must be null or {name, version, hash, source}"
            )
        if self.harness_setup is not None and not isinstance(self.harness_setup, dict):
            raise RunCheckpointCorruptError("Run checkpoint harness_setup must be null or an object")
        if not isinstance(self.maximize_scoring, bool):
            raise RunCheckpointCorruptError(
                "Run checkpoint maximize_scoring must be a boolean"
            )
        if (
            isinstance(self.change_requests_filed, bool)
            or not isinstance(self.change_requests_filed, int)
            or self.change_requests_filed < 0
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint change_requests_filed must be non-negative"
            )
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != self.SCHEMA_VERSION
        ):
            raise RunCheckpointIncompatibleError(
                "Unsupported run checkpoint schema version "
                f"{self.schema_version!r}; expected {self.SCHEMA_VERSION}"
            )
        if not isinstance(self.strategy_type, str) or not self.strategy_type:
            raise RunCheckpointCorruptError(
                "Run checkpoint strategy_type must be a non-empty string"
            )
        if not isinstance(self.goal, str):
            raise RunCheckpointCorruptError(
                "Run checkpoint goal must be a string"
            )
        if self.goal_hash != goal_hash(self.goal):
            raise RunCheckpointCorruptError(
                "Run checkpoint goal hash does not match its stored goal"
            )
        if (
            not isinstance(self.config_fingerprint, str)
            or not self.config_fingerprint
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint config_fingerprint must be a string"
            )
        if (
            not isinstance(self.status, str)
            or self.status not in self.VALID_STATUSES
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint status must be 'running' or 'completed'"
            )
        if (
            isinstance(self.completed_iterations, bool)
            or not isinstance(self.completed_iterations, int)
            or self.completed_iterations < 0
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint completed_iterations must be non-negative"
            )
        if (
            isinstance(self.cumulative_cost, bool)
            or not isinstance(self.cumulative_cost, (int, float))
            or not math.isfinite(float(self.cumulative_cost))
            or self.cumulative_cost < 0
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint cumulative_cost must be finite and non-negative"
            )
        if self.current_feedback is not None and not isinstance(
            self.current_feedback, str
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint current_feedback must be a string or null"
            )
        if (
            isinstance(self.elapsed_seconds, bool)
            or not isinstance(self.elapsed_seconds, (int, float))
            or not math.isfinite(float(self.elapsed_seconds))
            or self.elapsed_seconds < 0
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint elapsed_seconds must be finite and "
                "non-negative"
            )
        if not isinstance(self.cost_by_component, dict) or any(
            not isinstance(name, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
            for name, value in self.cost_by_component.items()
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint cost_by_component must map component names "
                "to finite non-negative numbers"
            )
        if self.last_stop is not None and (
            not isinstance(self.last_stop, str)
            or self.last_stop not in self.VALID_LAST_STOPS
        ):
            raise RunCheckpointCorruptError(
                "Run checkpoint last_stop must be one of "
                f"{sorted(self.VALID_LAST_STOPS)} or null"
            )
        if not isinstance(self.strategy_state, dict):
            raise RunCheckpointCorruptError(
                "Run checkpoint strategy_state must be an object"
            )
        try:
            json.dumps(self.strategy_state, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise RunCheckpointCorruptError(
                "Run checkpoint strategy_state must be JSON serializable"
            ) from exc

    def validate_resume(
        self,
        *,
        goal: str,
        strategy_type: str,
        config_fingerprint: str,
        cost_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.status == "completed":
            raise RunCheckpointCompletedError(
                "This evolution campaign is already completed and cannot be "
                "resumed without a future explicit override"
            )
        if self.goal_hash != goal_hash(goal) or self.goal != goal:
            raise RunCheckpointIncompatibleError(
                "Run checkpoint goal does not match the requested goal"
            )
        if self.strategy_type != strategy_type:
            raise RunCheckpointIncompatibleError(
                "Run checkpoint strategy mismatch: expected "
                f"{self.strategy_type!r}, requested {strategy_type!r}"
            )
        if cost_config is not None:
            cost_config = normalize_cost_config(cost_config)
        if cost_config is not None and self.cost_config != cost_config:
            changed = sorted(
                f"cost.{key}"
                for key in self.cost_config.keys() | cost_config.keys()
                if self.cost_config.get(key) != cost_config.get(key)
            )
            raise RunCheckpointIncompatibleError(
                "Run checkpoint cost configuration mismatch: " + ", ".join(changed)
            )
        if self.config_fingerprint != config_fingerprint:
            raise RunCheckpointIncompatibleError(
                "Run checkpoint configuration does not match the requested run"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RunCheckpointStore:
    """Read and atomically replace ``.kapso/run_state.json``."""

    RELATIVE_PATH = Path(".kapso") / "run_state.json"

    def __init__(self, workspace_dir: str):
        self.workspace_dir = Path(workspace_dir)
        self.path = self.workspace_dir / self.RELATIVE_PATH

    def exists(self) -> bool:
        return self.path.is_file()

    def require_new_run(self) -> None:
        """Only a resume may use a workspace with a checkpoint."""
        if self.exists():
            raise RunCheckpointExistsError(
                "This workspace already contains a run checkpoint; pass "
                "resume=True or choose a new output path"
            )

    def load(self) -> RunCheckpoint:
        if not self.path.is_file():
            raise RunCheckpointMissingError(
                f"No run checkpoint found at {self.path}"
            )
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RunCheckpointCorruptError(
                f"Could not read run checkpoint {self.path}: {exc}"
            ) from exc
        return RunCheckpoint.from_dict(data)

    def patch_budget_totals(
        self,
        *,
        elapsed_seconds: float,
        cumulative_cost: float,
        cost_by_component: Dict[str, float],
    ) -> None:
        """Patch ONLY the durable clock and spend on the stored checkpoint.

        Generic-strategy iterations span hours and full checkpoints save at
        iteration boundaries, so a preemption mid-iteration would rewind
        the budget on resume. This keeps both totals fresh without touching
        strategy_state (which the strategy may be mutating): the round that
        dies is redone, and what it paid stays paid. No file yet means nothing
        to patch; the bootstrap save owns first write."""
        if not self.exists():
            return
        checkpoint = self.load()
        checkpoint.elapsed_seconds = float(elapsed_seconds)
        checkpoint.cumulative_cost = float(cumulative_cost)
        checkpoint.cost_by_component = dict(cost_by_component)
        self.save(checkpoint)

    def patch_change_requests_filed(self, filed: int) -> None:
        """Patch ONLY the change-request count on the stored checkpoint, for
        the same reason as patch_budget_totals: the request is paid for from
        here on, and the next full save is an iteration boundary away."""
        if not self.exists():
            return
        checkpoint = self.load()
        checkpoint.change_requests_filed = filed
        self.save(checkpoint)

    def save(self, checkpoint: RunCheckpoint) -> None:
        checkpoint.validate_structure()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_path = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".run_state.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(
                    checkpoint.to_dict(),
                    handle,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        except Exception:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            raise
