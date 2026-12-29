# Development driver — the learner-as-candidate loop (design §4.4).
#
# One development run of a learner version: a FRESH disposable bank, the
# learn-set replayed chronologically with exam-before-lesson (each batch is
# hindcast against the evolving bank BEFORE ingestion — the training curve),
# then the real exam (grade_full on held-out) and the keep-best ledger row.
# Banks are disposable here; the artifact under development is the crew.
#
# The driver is deliberately dumb: batching is chronology + a size knob, the
# split is the exam's authority (batch disjointness asserted), and every
# decision that matters comes from the graders, not from here.

import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

from kapso.execution.coding_agents.factory import CodingAgentFactory
from kapso.learning.graders.frame import GradingFrame
from kapso.learning.graders.gauntlet import GauntletRunner
from kapso.learning.graders.split import assert_batch_disjoint
from kapso.learning.trajectory_store import TrajectoryStore
from kapso.learning.update_frame import UpdateFrame, init_bank

# What a version's row says until `kapso learn dev ab` has judged it.
AB_NOT_RUN = "not-run"


def _chronological_batches(
    split: Dict[str, Any], batch_size: int
) -> List[List[str]]:
    entries = sorted(split["learn"], key=lambda e: (str(e["date"]), e["id"]))
    ids = [entry["id"] for entry in entries]
    return [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]


class DevelopmentDriver:
    """Run one learner version through the development regime."""

    def __init__(
        self,
        store: TrajectoryStore,
        config: Dict[str, Any],
        agent_factory=CodingAgentFactory,
    ):
        self.store = store
        self.config = config
        self.learning_config = config["learning"]
        self.develop_config = self.learning_config["develop"]
        self.agent_factory = agent_factory

    def run(self, split: Dict[str, Any], learner_version: str) -> Path:
        """Fresh bank -> chronological exam-then-ingest over the learn set ->
        full exam on held-out -> versions ledger row. Returns the scorecard
        run dir."""
        root = Path(self.develop_config["run_root"]).expanduser() / learner_version
        if root.exists():
            raise FileExistsError(
                f"development run for {learner_version} already exists at {root} "
                f"— learner versions are immutable; bump the version"
            )
        root.mkdir(parents=True)
        bank_home = root / "bank-home.git"
        init_bank(str(bank_home))

        # Thread the disposable bank home through a run-scoped config copy —
        # the production bank config is never touched by development runs.
        run_config = {
            **self.config,
            "learning": {
                **self.learning_config,
                "bank": {"local_path": str(bank_home)},
            },
        }
        update_frame = UpdateFrame(
            self.store, run_config, agent_factory=self.agent_factory
        )
        grading = GradingFrame(
            self.store, run_config, agent_factory=self.agent_factory
        )

        batches = _chronological_batches(split, self.develop_config["batch_size"])
        curve: List[Dict[str, Any]] = []
        # The exam's allowed source surface is the bank's past: exactly the
        # learn trajectories already ingested. The current batch is not past
        # yet (exam-before-lesson), and held-out material never enters.
        ingested: List[str] = []
        for index, batch_ids in enumerate(batches):
            assert_batch_disjoint(split, batch_ids)
            bank_head = self._bank_head(bank_home)
            checkout = self._serving_checkout(root, bank_home, index)
            batch = []
            for trajectory_id in batch_ids:
                report_path = grading.grade_exam(
                    trajectory_id, str(checkout), bank_head,
                    str(root / "exams" / f"batch-{index:02d}"),
                    list(ingested),
                )
                report = yaml.safe_load(
                    report_path.read_text().split("---")[1]
                )
                curve.append({
                    "batch": index,
                    "trajectory": trajectory_id,
                    "hindcast": report.get("hindcast", {}),
                })
                batch.append({
                    "trajectory": trajectory_id,
                    "hindcast_report": str(report_path),
                })
            update_frame.run_update(
                batch, str(root / "updates"), learner_version
            )
            ingested.extend(batch_ids)
        with open(root / "training-curve.yaml", "w") as handle:
            yaml.safe_dump(curve, handle, sort_keys=False)

        # The traps run the finished crew on sandbox homes before the exam;
        # a FAIL rolls into the scorecard and forces the reject (§2.3).
        gauntlet_rollup = GauntletRunner(
            self.store, self.config, agent_factory=self.agent_factory
        ).run(learner_version)

        bank_head = self._bank_head(bank_home)
        exam_checkout = self._serving_checkout(root, bank_home, len(batches))
        scorecard_dir = grading.grade_full(
            split, str(exam_checkout), bank_head, learner_version,
            str(root / "graders"), gauntlet_rollup=gauntlet_rollup,
        )
        self._ledger_row(learner_version, scorecard_dir)
        return scorecard_dir

    # ------------------------------------------------------------- helpers

    def _bank_head(self, bank_home: Path) -> str:
        return subprocess.run(
            ["git", "--git-dir", str(bank_home), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    def _serving_checkout(self, root: Path, bank_home: Path, index: int) -> Path:
        """A pinned read-only checkout of the current head (what the exam's
        push replay reads)."""
        checkout = root / "serving" / f"head-{index:02d}"
        if checkout.exists():
            shutil.rmtree(checkout)
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", str(bank_home), str(checkout)],
            check=True, capture_output=True,
        )
        return checkout

    def _ledger_row(self, learner_version: str, scorecard_dir: Path) -> None:
        """The keep-best ledger (§4.4): every version's exam, beside the
        incumbent of that day; `promoted` says whether the version takes
        that place now or waits for its A/B check."""
        ledger = read_ledger(self.learning_config)
        scorecard = yaml.safe_load((scorecard_dir / "scorecard.yaml").read_text())
        row = {
            "version": learner_version,
            "previous": ledger["incumbent"],
            "scorecard": str(scorecard_dir / "scorecard.yaml"),
            "split_version": scorecard["split_version"],
            "decision": scorecard["verdict"]["decision"],
            "ab": AB_NOT_RUN,
            "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        ledger["versions"].append(row)
        if promoted(row, self.learning_config["ab"]):
            ledger["incumbent"] = learner_version
        elif row["decision"] == "accept":
            print(
                f"{learner_version} was accepted and waits for its A/B check (learning.ab.required): "
                f"kapso learn dev ab --learner-version {learner_version} --tasks <file>"
            )
        write_ledger(self.learning_config, ledger)


# ------------------------------------------------------- the versions ledger

def promoted(row: Dict[str, Any], ab_config: Dict[str, Any]) -> bool:
    """Whether a version takes the incumbent's place: its exam's `accept`,
    and an A/B win too where `learning.ab.required` asks for one. A check
    that did not run never counts as passed."""
    return row["decision"] == "accept" and (not ab_config["required"] or row["ab"] == "win")


def read_ledger(learning_config: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(learning_config["develop"]["versions_ledger"]).expanduser()
    return (yaml.safe_load(path.read_text()) if path.is_file() else None) or {"incumbent": None, "versions": []}


def write_ledger(learning_config: Dict[str, Any], ledger: Dict[str, Any]) -> None:
    path = Path(learning_config["develop"]["versions_ledger"]).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump(ledger, handle, sort_keys=False)


def accepted_version(learning_config: Dict[str, Any], learner_version: str) -> Dict[str, Any]:
    """The row of a version its exam accepted: the A/B check comes last, so
    a version without that is refused before any build."""
    rows = {row["version"]: row for row in read_ledger(learning_config)["versions"]}
    if learner_version not in rows:
        raise ValueError(f"{learner_version} is not in the versions ledger (`kapso learn dev develop` puts it there)")
    row = rows[learner_version]
    if row["decision"] != "accept":
        raise ValueError(f"{learner_version}'s exam said {row['decision']}: the A/B check is for an accepted version")
    return row


def record_ab_verdict(learning_config: Dict[str, Any], learner_version: str, verdict: str) -> None:
    """The A/B verdict on the version's row, and the promotion that waited
    for it when `learning.ab.required` is on."""
    ledger = read_ledger(learning_config)
    row = next(row for row in ledger["versions"] if row["version"] == learner_version)
    row["ab"] = verdict
    if learning_config["ab"]["required"] and promoted(row, learning_config["ab"]):
        ledger["incumbent"] = learner_version
    write_ledger(learning_config, ledger)
    print(f"Versions ledger: {learner_version} has ab: {verdict}; the incumbent is {ledger['incumbent']}")
