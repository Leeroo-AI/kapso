"""Git-native bank sharing: the bank home's `origin` remote IS the share
target. No remote in config — a bank carries its own, exactly like any
git repo, and `kapso experience share <url>` is how one gets attached.

All subprocess calls run with GIT_TERMINAL_PROMPT=0 so a missing
credential fails loudly in seconds instead of hanging on a prompt."""

import os
import tempfile
import subprocess
from pathlib import Path
from typing import Optional


def _git_env() -> dict:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git(home: Path, *args: str, check: bool = True, cwd: Optional[Path] = None):
    """Run git against a bare bank, or against a temporary checkout."""
    command = ["git"] if cwd is not None else ["git", "--git-dir", str(home)]
    if cwd is not None:
        command += ["-C", str(cwd)]
    command += list(args)
    return subprocess.run(command, check=check, capture_output=True, text=True, env=_git_env())


def _rebuild_derived_indexes(worktree: Path) -> None:
    """Recompile files that are projections of the card bodies and ledgers."""
    import yaml

    from kapso.learning.bank import Bank
    from kapso.learning.refs import extract_refs
    from kapso.learning.retriever import compile_probe_queue

    bank = Bank(str(worktree))
    edges = []
    for name, card in sorted(bank.cards.items()):
        for other in card.frontmatter.get("contradicts") or []:
            edges.append({"from": name, "to": str(other), "type": "contradicts"})
        supersedes = card.frontmatter.get("supersedes")
        for parent in supersedes if isinstance(supersedes, list) else []:
            edges.append({"from": name, "to": str(parent), "type": "supersedes"})
        for ref in extract_refs(card.body):
            if ref.startswith(("insights/", "procedures/", "/insights/", "/procedures/")):
                edges.append({"from": name, "to": ref.lstrip("/"), "type": "reference"})

    index = worktree / "index"
    index.mkdir(exist_ok=True)
    (index / "edges.yaml").write_text(yaml.safe_dump(edges, sort_keys=False))
    (index / "probe-queue.md").write_text(compile_probe_queue(bank))
    (worktree / "index.md").write_text(
        "# kapso knowledge bank\n\n"
        "- [insights](insights/index.md) — declarative memory\n"
        "- [procedures](procedures/index.md) — procedural memory\n"
    )
    for section, title in (("insights", "Insights"), ("procedures", "Procedures")):
        rows = [f"# {title}\n"]
        cards = [card for card in bank.cards.values() if card.kind_dir == section]
        for card in sorted(cards, key=lambda item: item.name):
            target = f"{card.name}.md" if section == "insights" else f"{card.name}/card.md"
            rows.append(f"- [{card.name}]({target}) — {card.hero}\n")
        (worktree / section / "index.md").write_text("".join(rows))


def _merge_append_only(path: Path, ours: str, theirs: str) -> None:
    """Resolve append-only journals while retaining every unique line."""
    merged = []
    for line in (ours.splitlines(), theirs.splitlines()):
        for item in line:
            if item not in merged:
                merged.append(item)
    path.write_text("\n".join(merged) + "\n")


def sync_bank(home: Path) -> str:
    """Synchronize a bank with ``origin/main`` without losing local lessons.

    The bank is bare, so divergent histories are merged in a disposable
    worktree. Card conflicts fail with their paths; derived indexes are
    rebuilt from the merged cards. Returns ``up-to-date``, ``fast-forward``,
    ``ahead`` or ``merged``.
    """
    if bank_origin(home) is None:
        return "local-only"
    fetched = _git(
        home, "fetch", "--quiet", "origin", "main:refs/kapso-sync/origin-main", "--tags",
        check=False,
    )
    if fetched.returncode != 0:
        raise RuntimeError(f"could not fetch bank origin: {fetched.stderr.strip()}")
    local = _git(home, "rev-parse", "refs/heads/main").stdout.strip()
    remote = _git(home, "rev-parse", "refs/kapso-sync/origin-main").stdout.strip()
    if local == remote:
        return "up-to-date"
    if _git(home, "merge-base", "--is-ancestor", local, remote, check=False).returncode == 0:
        _git(home, "update-ref", "refs/heads/main", remote, local)
        return "fast-forward"
    if _git(home, "merge-base", "--is-ancestor", remote, local, check=False).returncode == 0:
        return "ahead"

    with tempfile.TemporaryDirectory(prefix="kapso-bank-sync-") as scratch:
        worktree = Path(scratch) / "bank"
        _git(home, "worktree", "add", "--detach", str(worktree), local)
        try:
            merged = _git(
                home, "-c", "user.name=Kapso", "-c", "user.email=kapso@leeroo.com",
                "merge", "--no-commit", "--no-ff", "refs/kapso-sync/origin-main",
                cwd=worktree, check=False,
            )
            if merged.returncode != 0:
                conflicts = _git(home, "diff", "--name-only", "--diff-filter=U", cwd=worktree).stdout.splitlines()
                for relative in conflicts:
                    if relative in {"log.md", "sightings.md"}:
                        ours = _git(home, "show", f":2:{relative}", cwd=worktree).stdout
                        theirs = _git(home, "show", f":3:{relative}", cwd=worktree).stdout
                        _merge_append_only(worktree / relative, ours, theirs)
                        _git(home, "add", relative, cwd=worktree)
                remaining = _git(home, "diff", "--name-only", "--diff-filter=U", cwd=worktree).stdout.splitlines()
                if remaining:
                    _git(home, "merge", "--abort", cwd=worktree, check=False)
                    raise RuntimeError("bank histories conflict in: " + ", ".join(remaining))
            _rebuild_derived_indexes(worktree)
            _git(home, "add", "-A", cwd=worktree)
            _git(home, "-c", "user.name=Kapso", "-c", "user.email=kapso@leeroo.com",
                 "commit", "-m", "Merge shared bank origin/main", cwd=worktree)
            merged_head = _git(home, "rev-parse", "HEAD", cwd=worktree).stdout.strip()
            _git(home, "update-ref", "refs/heads/main", merged_head, local)
        finally:
            _git(home, "worktree", "remove", "--force", str(worktree), check=False)
    return "merged"


def bank_origin(home: Path) -> Optional[str]:
    """The bank's `origin` URL, or None when no remote is attached (the
    documented local-only state)."""
    result = subprocess.run(
        ["git", "--git-dir", str(home), "remote", "get-url", "origin"],
        capture_output=True, text=True, env=_git_env(),
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def bank_remote_error(home: Path, url: str) -> Optional[str]:
    """git's own failure text when `url` is not reachable with the
    caller's credentials; None when it is. The URL is probed directly, so
    a remote can be checked before it is attached."""
    result = subprocess.run(
        ["git", "--git-dir", str(home), "ls-remote", url],
        capture_output=True, text=True, env=_git_env(), timeout=60,
    )
    if result.returncode != 0:
        return result.stderr.strip()
    return None


def connect_bank(home: Path, url: str) -> None:
    """Attach `url` as the bank's origin and push the current bank there.
    Validates reachability before touching anything; the push is plain
    (no force) — a remote with unrelated history is rejected loudly."""
    error = bank_remote_error(home, url)
    if error:
        raise RuntimeError(
            f"bank remote {url} is not reachable with your git "
            f"credentials:\n{error}\n"
            "The bank's origin was left as it was. Fix access (ssh key / "
            "gh auth / credential helper) or the URL, then connect again."
        )
    subcommand = "set-url" if bank_origin(home) else "add"
    subprocess.run(
        ["git", "--git-dir", str(home), "remote", subcommand, "origin", url],
        check=True, env=_git_env(),
    )
    subprocess.run(
        ["git", "--git-dir", str(home), "push", "origin", "main", "--tags"],
        check=True, env=_git_env(),
    )
