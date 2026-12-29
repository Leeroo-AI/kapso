# The A/B check's runner (grader-scoring §2.5): the same tasks built twice,
# once served each of two banks, and the validation scores compared.
#
# A task is the command that builds it, with `{bank}` where the bank goes and
# `{campaign}` where the campaign directory goes. Both builds of a pair are
# that command with only those two replaced, so the bank is the one thing
# that differs, as long as the two share no folder they write to
# (`kapso build` keeps everything under its campaign). The run directory is
# the state: the banks are frozen and the plan written before the first
# build, a finished build is read and never rerun, a stopped one resumes
# from its checkpoint, and `verdict.yaml` lands last.

import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from kapso.execution.inbox import beside, read_launch_record
from kapso.execution.run_checkpoint import RunCheckpointStore
from kapso.experience.sources import bank_head, count_cards, require_bank
from kapso.handles import SOLUTION_RECORD, Solution
from kapso.learning.ab import ab_verdict, require_enough_pairs
from kapso.learning.bank_invariants import INDEXED_ONLY
from kapso.learning.develop import accepted_version, record_ab_verdict
from kapso.learning.retriever import exposure_ladder
from kapso.learning.serving_launch import PULL_LOG_FILE, SERVING_DIR
from kapso.learning.update_frame import init_bank

# The two sides' folder names. Neutral on purpose: the sessions see these
# paths, and must not read which bank is the one under test.
SIDES = {"candidate": "a", "incumbent": "b"}
PLACEHOLDERS = ("{bank}", "{campaign}")
PLAN_FILE = "plan.yaml"
VERDICT_FILE = "verdict.yaml"
_FOLDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# A bank to freeze: its home and the revision; None is a bank with no lesson.
BankAt = Optional[Tuple[Path, str]]


class ABRunner:
    """One A/B check: freeze two banks, build every task with each, judge."""

    def __init__(self, config: Dict[str, Any]):
        self.learning_config = config["learning"]
        self.ab_config = self.learning_config["ab"]

    def check_version(self, learner_version: str, tasks_path: str) -> Path:
        """A learner version's bank against the one it was accepted beside;
        the verdict goes on its row of the versions ledger."""
        previous = accepted_version(self.learning_config, learner_version)["previous"]
        homes = Path(self.learning_config["develop"]["run_root"]).expanduser()
        record = self._run(
            learner_version,
            candidate=(homes / learner_version / "bank-home.git", "HEAD"),
            incumbent=(homes / previous / "bank-home.git", "HEAD") if previous else None,
            tasks_path=tasks_path,
        )
        record_ab_verdict(self.learning_config, learner_version, record["verdict"])
        return self._write_verdict(learner_version, record)

    def check_lesson(self, lesson: str, tasks_path: str) -> Path:
        """Your bank at one lesson against your bank just before it."""
        home = Path(self.learning_config["bank"]["local_path"]).expanduser()
        record = self._run(lesson, candidate=(home, lesson), incumbent=(home, f"{lesson}^"), tasks_path=tasks_path)
        return self._write_verdict(lesson, record)

    # ------------------------------------------------------------ the run

    def _run_dir(self, name: str) -> Path:
        return (Path(self.ab_config["run_root"]).expanduser() / name).resolve()

    def _write_verdict(self, name: str, record: Dict[str, Any]) -> Path:
        path = self._run_dir(name) / VERDICT_FILE
        path.write_text(yaml.safe_dump(record, sort_keys=False))
        return path

    def _run(self, name: str, *, candidate: BankAt, incumbent: BankAt, tasks_path: str) -> Dict[str, Any]:
        run_dir = self._run_dir(name)
        if (run_dir / VERDICT_FILE).is_file():
            raise FileExistsError(
                f"{name} already has its verdict: {run_dir / VERDICT_FILE}; a second try would be picking a result"
            )
        tasks = load_tasks(tasks_path)
        if not run_dir.exists():
            require_enough_pairs(len(tasks), self.ab_config)
            self._freeze(run_dir, {"candidate": candidate, "incumbent": incumbent}, tasks)
        plan = yaml.safe_load((run_dir / PLAN_FILE).read_text())
        if plan["tasks"] != tasks:
            raise ValueError(f"the tasks changed since this check started; {run_dir / PLAN_FILE} holds the ones it runs")
        print(f"A/B check of {name}: {len(tasks)} tasks, {2 * len(tasks)} builds, one at a time, in {run_dir}")

        pairs: List[Dict[str, Any]] = []
        for index, task in enumerate(tasks):
            # The side that goes first alternates, so a slow drift (a
            # provider's day, the machine's load) falls on both.
            sides = list(SIDES) if index % 2 == 0 else list(reversed(SIDES))
            builds = {side: self._build(run_dir, task, side, plan[side]["head"]) for side in sides}
            pairs.append({
                "task": task["name"],
                "maximize": shared_direction(task["name"], [builds[side]["campaign"] for side in SIDES]),
                **{side: builds[side] for side in SIDES},
            })

        judged = ab_verdict([
            {"maximize": pair["maximize"], **{side: pair[side]["score"] for side in SIDES}} for pair in pairs
        ], plan["rule"])
        for pair, difference in zip(pairs, judged["differences"]):
            pair["difference"] = difference
        return {
            "verdict": judged["verdict"], "chance": judged["chance"], "rule": plan["rule"],
            **{side: plan[side] for side in SIDES}, "pairs": pairs,
        }

    def _freeze(self, run_dir: Path, banks: Dict[str, BankAt], tasks: List[Dict[str, str]]) -> None:
        """Both banks copied at their commits, with the tasks and the rule
        beside them, made aside and renamed into place last: a check has
        all of it or has not started, and an edit of the config or of a
        bank afterwards changes nothing in it."""
        commits = {side: _commit_of(*bank) if bank else None for side, bank in banks.items()}
        if commits["candidate"] == commits["incumbent"]:
            raise ValueError(f"both sides are the same bank ({commits['candidate'][:12]}): nothing to compare")
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run_dir.parent, prefix=f".{run_dir.name}-") as scratch:
            making = Path(scratch) / run_dir.name
            plan: Dict[str, Any] = {
                "rule": {key: self.ab_config[key] for key in ("pairs", "false_win_rate")}, "tasks": tasks,
            }
            for side, bank in banks.items():
                frozen = making / "banks" / f"{SIDES[side]}.git"
                if bank is None:
                    init_bank(str(frozen))
                else:
                    frozen.parent.mkdir(parents=True, exist_ok=True)
                    _git("clone", "--bare", "--quiet", bank[0], frozen)
                    _git("-C", frozen, "update-ref", "refs/heads/main", commits[side])
                head = bank_head(frozen)
                plan[side] = {
                    "bank": f"{bank[0]} at {bank[1]}" if bank else "a bank with no lesson",
                    "head": head, "cards": count_cards(frozen, head),
                }
            (making / PLAN_FILE).write_text(yaml.safe_dump(plan, sort_keys=False))
            making.rename(run_dir)

    def _build(self, run_dir: Path, task: Dict[str, str], side: str, head: str) -> Dict[str, Any]:
        """One build, run unless it already finished, then read."""
        campaign = run_dir / "builds" / task["name"] / SIDES[side]
        if not _finished(campaign):
            values = dict(zip(PLACEHOLDERS, (str(run_dir / "banks" / f"{SIDES[side]}.git"), str(campaign))))
            argv = [_filled(part, values) for part in shlex.split(task["command"])]
            if RunCheckpointStore(str(campaign)).exists():
                argv.append("--resume")
            log_path = beside(campaign, ".log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {task['name']} ({SIDES[side]}): building, log {log_path}")
            with open(log_path, "a", encoding="utf-8") as log:
                exit_code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
            if not _finished(campaign):
                raise RuntimeError(
                    f"{task['name']}: the build at {campaign} did not finish (exit {exit_code}); {log_path} says why. "
                    "Run the same command again to go on: finished builds are kept"
                )
        return read_build(campaign, head)


# ------------------------------------------------------------------ helpers

def load_tasks(path: str) -> List[Dict[str, str]]:
    """The tasks file: a YAML list of {name, command}, the name fit for a
    folder and each command saying where the bank and the campaign go."""
    tasks = yaml.safe_load(Path(path).expanduser().read_text())
    if not isinstance(tasks, list) or not all(
        isinstance(task, dict) and set(task) == {"name", "command"} and all(isinstance(value, str) for value in task.values())
        for task in tasks
    ):
        raise ValueError(f"{path} is not a tasks file: a YAML list of {{name, command}}, both text")
    for task in tasks:
        if not _FOLDER_NAME.fullmatch(task["name"]):
            raise ValueError(f"{path}: {task['name']!r} names the task's folder: letters, digits, dots, dashes and underscores")
        missing = [placeholder for placeholder in PLACEHOLDERS if placeholder not in task["command"]]
        if missing:
            raise ValueError(f"{path}: the command of {task['name']} has no {' and no '.join(missing)}")
    if len({task["name"] for task in tasks}) != len(tasks):
        raise ValueError(f"{path}: two tasks share a name")
    return tasks


def read_build(campaign: Path, head: str) -> Dict[str, Any]:
    """A finished build's validation score, refused when the score cannot
    be compared: an evaluation the build wrote itself or changed on the
    way, or anything served but the frozen bank."""
    solution = Solution.open(campaign)
    if not read_launch_record(campaign)["eval_dir"]:
        raise ValueError(f"{campaign}: the task gives no evaluation, so each build scored itself its own way")
    if solution.evaluator is not None and solution.evaluator.version != 1:
        raise ValueError(
            f"{campaign}: the evaluator changed during the build (evaluation_maintainer.max_change_requests: 0 prevents it)"
        )
    served = [source.head for source in solution.experience]
    if served != [head]:
        raise ValueError(f"{campaign}: served {served or 'nothing'}, not the bank under test alone ({head})")
    pull_log = campaign / SERVING_DIR / PULL_LOG_FILE
    ladder = exposure_ladder(pull_log) if pull_log.is_file() else {}
    return {
        "campaign": str(campaign),
        "score": solution.score,
        "lessons_opened": sorted(card for card, sources in ladder.items() if set(sources.values()) != {INDEXED_ONLY}),
        "failed_sessions": len(solution.session_failures),
    }


def shared_direction(task: str, campaigns: List[str]) -> bool:
    """Whether the pair's score is one to maximize, once both builds are
    seen to be of one task: a build reads the brief and the harness when it
    starts, so an edit between the two makes them different tasks."""
    first, second = (RunCheckpointStore(campaign).load() for campaign in campaigns)
    for what, one, other in (
        ("brief", first.goal_hash, second.goal_hash),
        ("harness", first.harness, second.harness),
        ("scoring direction", first.maximize_scoring, second.maximize_scoring),
    ):
        if one != other:
            raise ValueError(f"{task}: the {what} changed between the two builds, so they are not a pair")
    return first.maximize_scoring


def _finished(campaign: Path) -> bool:
    """Delivered, and not paused for a person's answer."""
    return (campaign / SOLUTION_RECORD).is_file() and Solution.open(campaign).stopped_reason != "waiting_for_user"


def _filled(part: str, values: Dict[str, str]) -> str:
    for placeholder, value in values.items():
        part = part.replace(placeholder, value)
    return part


def _commit_of(home: Path, revision: str) -> str:
    """The commit a revision of a bank names; a mistyped lesson or a bank
    that is not on this machine is refused before anything is made."""
    require_bank(home, str(home))
    found = subprocess.run(
        ["git", "-C", str(home), "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"],
        capture_output=True, text=True,
    )
    if found.returncode != 0:
        raise ValueError(f"the bank at {home} has no {revision} (`git -C {home} tag` lists its lessons)")
    return found.stdout.strip()


def _git(*arguments: Any) -> str:
    return subprocess.run(
        ["git", *map(str, arguments)], check=True, capture_output=True, text=True,
    ).stdout.strip()
