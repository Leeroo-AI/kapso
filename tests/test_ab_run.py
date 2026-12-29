# The A/B check end to end (grader-scoring §2.5) on a build that is a real
# subprocess leaving a campaign's real records, its score the number of
# lessons it was served. Each test is a way the comparison could stop being
# one: the banks or the rule moving, a build rerun or half finished, another
# bank served, scores that do not mean the same thing, a promotion too early.

import json
import subprocess
import sys

import pytest
import yaml

from kapso.cli import main
from kapso.execution.inbox import write_launch_record
from kapso.execution.run_checkpoint import RunCheckpoint, RunCheckpointStore, config_fingerprint
from kapso.learning.ab_run import ABRunner, load_tasks
from kapso.learning.develop import read_ledger, write_ledger
from kapso.learning.update_frame import BANK_COMMITTER, clone_bank, init_bank
from tests.handles_support import make_solution

LESSON = "lr_20260102T000000"

# Standard library only, so twelve builds take a second: it copies a
# finished campaign's records and fills in what this build was served.
FAKE_BUILD = '''
import argparse, json, shutil, subprocess, sys
from pathlib import Path

parser = argparse.ArgumentParser()
for flag in ("--experience", "--output", "--task", "--settings"):
    parser.add_argument(flag)
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()
settings = json.loads(Path(args.settings).read_text())
campaign, bank = Path(args.output), args.experience
with open(settings["calls"], "a") as handle:
    handle.write(json.dumps({"task": args.task, "side": campaign.name, "resume": args.resume}) + "\\n")
print("building", args.task)
finished, kapso_dir = Path(settings["finished"]), campaign / ".kapso"
if settings.get("dies_at") == [args.task, campaign.name] and not args.resume:
    kapso_dir.mkdir(parents=True)
    shutil.copy2(finished / ".kapso" / "run_state.json", kapso_dir)
    sys.exit(3)
shutil.copytree(finished, campaign, dirs_exist_ok=True)


def git(*command):
    return subprocess.run(["git", "-C", bank, *command], check=True, capture_output=True, text=True).stdout.split()


def change(name, **fields):
    path = kapso_dir / name
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


lessons = [name for name in git("ls-tree", "-r", "--name-only", "HEAD") if name.startswith("insights/lesson-")]
change("launch.json", eval_dir=settings.get("eval_dir", "/evaluation"))
change("solution.json", score=0.7 + len(lessons) / 100, stopped_reason=settings.get("stopped_reason", "max_iterations"),
       experience=[{"reference": bank, "kind": "bank", "resolved": bank, "provenance": "p", "scope": "all",
                    "head": settings.get("head", git("rev-parse", "HEAD")[0])}])
if settings.get("harness_changes") and campaign.name == "b":
    change("run_state.json", harness={"name": "h", "version": "2", "hash": "f" * 64, "source": "./h"})
log = kapso_dir / "serving" / "serving-pull.jsonl"
log.parent.mkdir()
log.write_text(json.dumps({"served": [{"card": "lesson-1", "source": bank, "exposure": "read"}],
                           "listed": [{"card": "lesson-2", "source": bank}]}) + "\\n")
'''


def finished_campaign(path):
    """The records a finished campaign leaves, written by the code that writes them."""
    RunCheckpointStore(str(path)).save(RunCheckpoint.create(
        strategy_type="generic", goal="g", config_fingerprint=config_fingerprint({}), status="running",
        completed_iterations=1, cumulative_cost=0.0, current_feedback=None, strategy_state={}, elapsed_seconds=1.0,
        maximize_scoring=True,
    ))
    write_launch_record(path, {"eval_dir": "/evaluation"})
    make_solution(path).save()
    return path


def git(*arguments):
    return subprocess.run(["git", *map(str, arguments)], check=True, capture_output=True, text=True).stdout.strip()


def teach(world, number):
    """One more lesson in your bank, as learn() leaves it: a commit and its tag."""
    (world["edit"] / "insights" / f"lesson-{number}.md").write_text(f"---\nname: lesson-{number}\n---\n")
    git("-C", world["edit"], "add", "-A")
    git("-C", world["edit"], *BANK_COMMITTER, "commit", "-m", f"lesson {number}")
    git("-C", world["edit"], "tag", f"lr_2026010{number}T000000")
    git("-C", world["edit"], "push", "origin", "main", "--tags")


@pytest.fixture
def world(tmp_path):
    """Your bank with two lessons, six tasks, and the config of a check."""
    world = {"path": tmp_path, "home": tmp_path / "bank.git", "edit": tmp_path / "edit",
             "settings": tmp_path / "settings.json", "tasks": tmp_path / "tasks.yaml",
             "finished": finished_campaign(tmp_path / "finished")}
    init_bank(str(world["home"]))
    clone_bank(world["home"], world["edit"])
    teach(world, 1)
    teach(world, 2)
    build = tmp_path / "fake_build.py"
    build.write_text(FAKE_BUILD)
    world["tasks"].write_text(yaml.safe_dump([
        {"name": f"t{number}", "command": f"{sys.executable} {build} --task t{number} --settings {world['settings']} "
                                          "--experience {bank} --output {campaign}"}
        for number in range(6)
    ]))
    world["config"] = {"learning": {
        "ab": {"required": False, "pairs": 6, "false_win_rate": 0.02, "run_root": str(tmp_path / "ab")},
        "bank": {"local_path": str(world["home"])},
        "develop": {"run_root": str(tmp_path / "develop"), "versions_ledger": str(tmp_path / "versions.yaml")},
    }}
    behave(world)
    return world


def behave(world, **settings):
    """What the fake build does from here on."""
    world["settings"].write_text(json.dumps(
        {"calls": str(world["path"] / "calls.jsonl"), "finished": str(world["finished"]), **settings}
    ))


def builds(world):
    return [json.loads(line) for line in (world["path"] / "calls.jsonl").read_text().splitlines()]


def check_lesson(world, lesson=LESSON):
    return yaml.safe_load(ABRunner(world["config"]).check_lesson(lesson, str(world["tasks"])).read_text())


def test_the_command_judges_a_lesson_against_the_bank_just_before_it(world, monkeypatch, capsys):
    # Through the shell's door and the shipped defaults: six tasks, 2%.
    config = world["path"] / "kapso-config.yaml"
    config.write_text(yaml.safe_dump({"learning": {
        "bank": {"local_path": str(world["home"])}, "ab": {"run_root": str(world["path"] / "ab")},
    }}))
    monkeypatch.setattr(sys, "argv", ["kapso", "learn", "dev", "ab", "--lesson", LESSON,
                                      "--tasks", str(world["tasks"]), "--config", str(config)])
    main()
    printed = capsys.readouterr().out
    assert "  t0: new 0.72, old 0.71 (+1.39%); lessons opened: 1\n" in printed
    assert "Verdict: win. Two equal banks would look this good 1.6% of the time; a win needs 2% or less." in printed

    record = yaml.safe_load((world["path"] / "ab" / LESSON / "verdict.yaml").read_text())
    assert (record["candidate"]["cards"], record["incumbent"]["cards"]) == (2, 1)
    assert record["pairs"][0]["candidate"]["lessons_opened"] == ["lesson-1"]   # listed is not opened
    # Twelve builds; the side that goes first alternates; each keeps its log.
    assert [build["side"] for build in builds(world)][:4] == ["a", "b", "b", "a"] and len(builds(world)) == 12
    assert (world["path"] / "ab" / LESSON / "builds" / "t0" / "a.log").read_text() == "building t0\n"


def test_a_started_check_keeps_its_banks_and_its_rule_and_goes_on_where_it_stopped(world):
    behave(world, dies_at=["t1", "a"])
    with pytest.raises(RuntimeError, match=r"did not finish \(exit 3\)"):
        check_lesson(world)
    teach(world, 3)                                               # your bank moves on
    world["config"]["learning"]["ab"]["false_win_rate"] = 0.001   # and somebody moves the bar

    record = check_lesson(world)

    assert record["candidate"]["cards"] == 2 and record["verdict"] == "win"
    assert [build for build in builds(world) if build["resume"]] == [{"task": "t1", "side": "a", "resume": True}]
    assert len(builds(world)) == 13   # twelve and the one that died: nothing finished ran twice


def test_a_verdict_stands_and_changed_tasks_are_refused(world):
    behave(world, dies_at=["t0", "a"])
    with pytest.raises(RuntimeError):
        check_lesson(world)
    kept = world["tasks"].read_text()
    world["tasks"].write_text(kept.replace("name: t4", "name: easier"))
    with pytest.raises(ValueError, match="the tasks changed"):
        check_lesson(world)
    world["tasks"].write_text(kept)
    check_lesson(world)
    with pytest.raises(FileExistsError, match="already has its verdict"):
        check_lesson(world)


def test_a_check_that_cannot_start_leaves_nothing_behind(world):
    with pytest.raises(ValueError, match="has no lr_typo"):
        check_lesson(world, "lr_typo")
    tasks = yaml.safe_load(world["tasks"].read_text())
    world["tasks"].write_text(yaml.safe_dump(tasks[:5]))
    with pytest.raises(ValueError, match="asks for at least 6"):
        check_lesson(world)
    assert not list((world["path"] / "ab").glob("*")) and not (world["path"] / "calls.jsonl").exists()


@pytest.mark.parametrize("tasks, refusal", [
    ([{"name": "t", "command": "kapso build --output {campaign}"}], "no {bank}"),
    ([{"name": "../t", "command": "x {bank} {campaign}"}], "names the task's folder"),
    ([{"name": "t", "command": "x {bank} {campaign}"}] * 2, "share a name"),
    ({"t": "x {bank} {campaign}"}, "is not a tasks file"),
])
def test_a_tasks_file_that_cannot_make_pairs_is_refused(tmp_path, tasks, refusal):
    path = tmp_path / "tasks.yaml"
    path.write_text(yaml.safe_dump(tasks))
    with pytest.raises(ValueError, match=refusal):
        load_tasks(str(path))


@pytest.mark.parametrize("settings, refusal, ran", [
    ({"eval_dir": None}, "gives no evaluation", 1),
    ({"head": "f" * 40}, "not the bank under test alone", 1),
    ({"stopped_reason": "waiting_for_user"}, "did not finish", 1),
    ({"harness_changes": True}, "the harness changed between the two builds", 2),
])
def test_builds_that_cannot_be_compared_stop_the_check_at_once(world, settings, refusal, ran):
    behave(world, **settings)
    with pytest.raises((ValueError, RuntimeError), match=refusal):
        check_lesson(world)
    assert len(builds(world)) == ran   # not after all twelve


@pytest.mark.parametrize("required", [True, False])
def test_a_win_is_recorded_and_promotes_only_a_version_that_waited_for_it(world, required):
    config = world["config"]
    config["learning"]["ab"]["required"] = required
    for version, revision in (("crew_v1", "lr_20260101T000000"), ("crew_v2", LESSON)):
        home = world["path"] / "develop" / version / "bank-home.git"
        home.parent.mkdir(parents=True)
        git("clone", "--bare", "--quiet", world["home"], home)
        git("-C", home, "update-ref", "refs/heads/main", git("-C", home, "rev-parse", f"{revision}^{{commit}}"))
    # crew_v2 was accepted beside crew_v1; a later crew_v4 is the incumbent.
    write_ledger(config["learning"], {"incumbent": "crew_v4", "versions": [
        {"version": "crew_v2", "previous": "crew_v1", "decision": "accept", "ab": "not-run"},
        {"version": "crew_v3", "previous": "crew_v2", "decision": "reject", "ab": "not-run"},
    ]})

    ABRunner(config).check_version("crew_v2", str(world["tasks"]))

    ledger = read_ledger(config["learning"])
    assert ledger["versions"][0]["ab"] == "win"
    assert ledger["incumbent"] == ("crew_v2" if required else "crew_v4")
    with pytest.raises(ValueError, match="exam said reject"):
        ABRunner(config).check_version("crew_v3", str(world["tasks"]))


def test_a_first_version_is_judged_against_a_bank_with_no_lesson(world):
    home = world["path"] / "develop" / "crew_v1" / "bank-home.git"
    home.parent.mkdir(parents=True)
    git("clone", "--bare", "--quiet", world["home"], home)
    write_ledger(world["config"]["learning"], {"incumbent": "crew_v1", "versions": [
        {"version": "crew_v1", "previous": None, "decision": "accept", "ab": "not-run"},
    ]})
    record = yaml.safe_load(ABRunner(world["config"]).check_version("crew_v1", str(world["tasks"])).read_text())
    assert record["verdict"] == "win"
    assert (record["candidate"]["cards"], record["incumbent"]["cards"]) == (2, 0)
