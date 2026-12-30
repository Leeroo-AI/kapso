# bank_remote — git-native share-remote contracts (onboarding E2E
# finding #1: the remote lives IN the bank as `origin`, never in config;
# Rule 9: each test names its regression). All remotes here are local
# bare repos — real git, no network, no credentials.

import subprocess
from pathlib import Path

import pytest

from kapso.learning.bank_remote import (
    bank_origin,
    connect_bank,
    sync_bank,
)
from kapso.learning.update_frame import init_bank
from tests.test_bank_retriever import card_text


def make_home(tmp_path) -> Path:
    home = tmp_path / "bank.git"
    init_bank(str(home))
    return home


def make_share(tmp_path, name="share.git") -> Path:
    share = tmp_path / name
    subprocess.run(["git", "init", "--bare", "-q", str(share)], check=True)
    return share


def git_head(git_dir: Path) -> str:
    return subprocess.run(
        ["git", "--git-dir", str(git_dir), "rev-parse", "main"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def test_origin_absent_then_connect_roundtrip(tmp_path):
    # Regression: a fresh bank is local-only (origin None — the documented
    # default), and connect attaches origin AND pushes, so the share
    # remote immediately holds the bank another machine could clone.
    home = make_home(tmp_path)
    assert bank_origin(home) is None
    share = make_share(tmp_path)
    connect_bank(home, str(share))
    assert bank_origin(home) == str(share)
    assert git_head(share) == git_head(home)


def test_connect_twice_moves_origin(tmp_path):
    # Regression: re-connect must set-url, not add (git errors on a
    # second `remote add origin`).
    home = make_home(tmp_path)
    first = make_share(tmp_path, "first.git")
    second = make_share(tmp_path, "second.git")
    connect_bank(home, str(first))
    connect_bank(home, str(second))
    assert bank_origin(home) == str(second)
    assert git_head(second) == git_head(home)


def test_connect_to_unreachable_url_leaves_the_bank_untouched(tmp_path):
    # Regression: connect attached the URL before probing it, so a typo
    # left a broken origin behind and every later learn() failed its
    # preflight on it. A failed connect must keep the origin it found:
    # none on a local-only bank, the old one on a connected bank.
    home = make_home(tmp_path)
    with pytest.raises(RuntimeError, match="not reachable"):
        connect_bank(home, str(tmp_path / "typo.git"))
    assert bank_origin(home) is None

    share = make_share(tmp_path)
    connect_bank(home, str(share))
    with pytest.raises(RuntimeError, match="not reachable"):
        connect_bank(home, str(tmp_path / "typo.git"))
    assert bank_origin(home) == str(share)


def test_sync_merges_divergent_bare_banks_and_keeps_append_only_journals(tmp_path):
    """Regression: two writers can recover a bare bank after both commit."""
    seed = make_home(tmp_path / "seed")
    remote = tmp_path / "team.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True)
    alice = tmp_path / "alice.git"
    bob = tmp_path / "bob.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(remote), str(alice)], check=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(remote), str(bob)], check=True)
    for home in (alice, bob):
        subprocess.run(
            ["git", "--git-dir", str(home), "remote", "set-url", "origin", str(remote)],
            check=True,
        )

    def append(home, name, target):
        work = tmp_path / f"work-{name}"
        subprocess.run(["git", "clone", "-q", str(home), str(work)], check=True)
        path = work / "log.md"
        path.write_text(path.read_text() + f"- {name}\n")
        (work / "insights" / f"{name}.md").write_text(card_text(name))
        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(work), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", name],
            check=True, capture_output=True,
        )
        subprocess.run(["git", "-C", str(work), "push", "-q", str(target), "main"], check=True)

    append(alice, "alice", remote)
    append(bob, "bob", bob)
    assert sync_bank(bob) == "merged"
    journal = subprocess.run(
        ["git", "--git-dir", str(bob), "show", "main:log.md"],
        check=True, capture_output=True, text=True,
    ).stdout
    assert "- alice\n" in journal and "- bob\n" in journal
    assert subprocess.run(
        ["git", "--git-dir", str(bob), "cat-file", "-e", "main:insights/alice.md"],
        check=False,
    ).returncode == 0
    assert subprocess.run(
        ["git", "--git-dir", str(bob), "cat-file", "-e", "main:insights/bob.md"],
        check=False,
    ).returncode == 0


def test_sync_refuses_a_same_card_conflict_without_moving_the_bank(tmp_path):
    """Regression: a merge never silently chooses one writer's card."""
    seed = make_home(tmp_path / "seed")
    remote = tmp_path / "team.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True)
    bob = tmp_path / "bob.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(remote), str(bob)], check=True)
    subprocess.run(["git", "--git-dir", str(bob), "remote", "set-url", "origin", str(remote)], check=True)

    alice_work = tmp_path / "work-alice"
    bob_work = tmp_path / "work-bob"
    for work, text in ((alice_work, "alice"), (bob_work, "bob")):
        subprocess.run(["git", "clone", "-q", str(seed), str(work)], check=True)
        (work / "insights" / "shared.md").write_text(card_text("shared", body=f"# {text}\n\n**Rule:** {text}\n"))
        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(work), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", text],
            check=True, capture_output=True,
        )
    subprocess.run(["git", "-C", str(alice_work), "push", "-q", str(remote), "main"], check=True)
    subprocess.run(["git", "-C", str(bob_work), "push", "-q", str(bob), "main"], check=True)
    before = git_head(bob)
    with pytest.raises(RuntimeError, match=r"insights/shared\.md"):
        sync_bank(bob)
    assert git_head(bob) == before
