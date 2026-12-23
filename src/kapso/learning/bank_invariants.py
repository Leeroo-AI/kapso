# Bank transaction validation — diff invariants + evidence admission.
#
# Design: update-crew doc §7 (the six-step validation's mechanical heart) +
# main doc §4.3/§5.2. The proposal medium is the working tree: the crew edits
# card files directly, and trust lives HERE — the frame validates the final
# diff against these invariants and rejects the whole transaction on any
# violation. Every check is a named finding.
#
# Scope notes, stated honestly: sightings changes are validated as
# set-additions/removals (an in-place edit is indistinguishable from
# remove+add at this layer; the critic owns entry-rewrite honesty). The
# verdict-earnability checks are v1 mechanical proxies (delta + significance
# marks present); semantic honesty is the critic's and assessor's job.

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from kapso.experience.reference import MINE

# The exposure ladder's first rung (kapso.learning.retriever.EXPOSURE_LEVELS):
# a card listed by `bank_index` and never opened. Attribution starts at
# the next rung.
INDEXED_ONLY = "indexed"
from kapso.learning.bank import (
    EVIDENCE_VERDICTS,
    Bank,
    Card,
    RELIABILITY_STATES,
    REPORTED_VERDICT,
)
from kapso.learning.trajectory_store import TrajectoryStore

# The claim layer: changes here are versioned (one bump + one log entry per
# transaction). Evidence appends and reliability re-scores do not bump — the
# version identifies the claim text, and evidence entries pin card_version.
CLAIM_LAYER_FIELDS = (
    # title/description left the ledger with card format v2 — both are
    # derived from the body (H1 heading, **Rule:** line), which is itself
    # part of the claim signature below.
    "type", "tags", "scope", "scope_conditions",
    "probe", "supersedes", "contradicts", "representation", "entrypoint",
    "preconditions", "replay",
    # The reliability block is served with the card — a reassessment (score,
    # state, or rationale movement) is a claim-layer event (B6 live finding:
    # settlements must move or re-affirm the scores, and the re-affirmation
    # itself versions).
    "reliability",
)

_DELTA_PATTERN = re.compile(r"[+\-−±]\s?\d+\.\d+")
_NUMBER_PATTERN = re.compile(r"\d+\.\d{2,}")

# Negated serving ("never served", "served nowhere", "not in any brief") is
# an independence statement, not a participation claim (founding-bank
# self-review finding). Shared by evidence admission and the probe queue's
# exposure count.
NEGATED_SERVING_PHRASES = ("never served", "served nowhere", "not served",
                           "no brief", "not in any brief", "pre-bank")


def usage_negates_serving(usage: str) -> bool:
    lower = usage.lower()
    return any(phrase in lower for phrase in NEGATED_SERVING_PHRASES)


def usage_claims_serving(usage: str) -> bool:
    """Does this usage prose claim the card participated (served, cited, or
    probe-tested)? Negation-aware."""
    if usage_negates_serving(usage):
        return False
    lower = usage.lower()
    return any(word in lower for word in ("served", "cited", "probe"))


# The card template (user-approved 2026-08-21): the body IS the card an ML
# engineer reads cold — H1 title (the rule as a plain sentence), a
# **Rule:** paragraph, three sections, and a closing **Confidence:** line
# that mirrors reliability.plain. Machine ledger lives below the `---`.
BODY_SECTIONS = ("## Is this your situation?", "## What to do",
                 "## Why believe this")
_CONFIDENCE_PATTERN = re.compile(r"\*\*Confidence:\*\*\s*(.+)\Z", re.S)
_RULE_TEXT_PATTERN = re.compile(r"\*\*Rule:\*\*\s*(.+?)(?:\n\s*\n|\n#|\Z)", re.S)
# Abstraction leaks: evidence pointers AND our namespace tokens (dataset
# slugs, learner-run ids, archived-run ids) never appear in a body — the
# card states the mechanism class; instances live in the ledger.
_ARTIFACT_REF_PATTERN = re.compile(
    r"\[E\d|mined/|\bflow-\d|\brel-[a-z]|\blr_\d|\brun_\d"
)


def body_confidence_text(body: str) -> Optional[str]:
    """The body's closing **Confidence:** text, whitespace-collapsed."""
    match = _CONFIDENCE_PATTERN.search(body)
    return " ".join(match.group(1).split()) if match else None


def body_contract_gaps(body: str, floors: Dict[str, int]) -> List[str]:
    """Missing or under-substantiated template elements, named. Shared by
    the transaction validator (touched cards must conform) and the seeder
    (non-conforming cards queue for rewrite). floors: {rule, section,
    confidence} minimum word counts."""
    gaps: List[str] = []
    if not body.startswith("# "):
        gaps.append("missing `# <title>` heading (the rule as a sentence)")
    rule = _RULE_TEXT_PATTERN.search(body)
    if not rule:
        gaps.append("missing `**Rule:**` paragraph")
    elif len(rule.group(1).split()) < floors["rule"]:
        gaps.append(f"`**Rule:**` too thin ({len(rule.group(1).split())} "
                    f"words < {floors['rule']})")
    positions = []
    for index, section in enumerate(BODY_SECTIONS):
        at = body.find(section)
        if at < 0:
            gaps.append(f"missing {section!r}")
            continue
        positions.append(at)
        tail = body.split(section, 1)[1]
        for later in BODY_SECTIONS[index + 1:]:
            tail = tail.split(later, 1)[0]
        tail = _CONFIDENCE_PATTERN.sub("", tail)
        words = len(tail.split())
        if words < floors["section"]:
            gaps.append(
                f"{section!r} is slogan-thin ({words} words < "
                f"{floors['section']})"
            )
    if positions != sorted(positions):
        gaps.append("sections out of template order")
    confidence = body_confidence_text(body)
    if confidence is None:
        gaps.append("missing closing `**Confidence:**` line")
    elif len(confidence.split()) < floors["confidence"]:
        gaps.append(f"`**Confidence:**` too thin ({len(confidence.split())} "
                    f"words < {floors['confidence']})")
    if _ARTIFACT_REF_PATTERN.search(body):
        gaps.append("internal artifact references in body ([En], mined/, "
                    "flow-N) — evidence pointers live in the ledger")
    return gaps


def _claim_signature(card: Card) -> Dict[str, Any]:
    signature = {field: card.frontmatter.get(field) for field in CLAIM_LAYER_FIELDS}
    signature["body"] = card.body
    return signature


def _version(card: Card) -> Optional[int]:
    return (card.frontmatter.get("provenance") or {}).get("version")


class BankTransactionValidator:
    """Validate `after` (the working tree) against `before` (the committed
    state). Pure function of two Bank views + context; findings, never
    repairs."""

    def __init__(self, before: Bank, after: Bank, body_floors: Dict[str, int]):
        self.before = before
        self.after = after
        self.body_floors = body_floors

    def validate(self) -> List[str]:
        findings: List[str] = []
        findings += self._check_removals_are_moves()
        findings += self._check_decoys_untouched()
        for name in sorted(set(self.before.cards) & set(self.after.cards)):
            findings += self._check_card_evolution(
                self.before.cards[name], self.after.cards[name]
            )
        findings += self._check_contradicts_symmetry()
        findings += self._check_supersede_shapes()
        findings += self._check_sightings()
        findings += self._check_body_contract()
        findings += self._check_confidence_sync()
        findings += self._check_card_files_are_loadable()
        findings += self._check_plain_files()
        return findings

    # --------------------------------------------- on-disk loadability

    def _check_card_files_are_loadable(self) -> List[str]:
        """Every committed card file must be one the read layer LOADS.

        Insights live at `insights/<slug>.md`, procedures at
        `procedures/<slug>/card.md` (design §3.1). A crew that writes a
        procedure as a flat `procedures/<slug>.md` commits a card that
        Bank never loads: invisible to bank_index, bank_get_card, the
        probe queue and every grading surface, while the lesson reports
        it as created (found live 2026-08-24 — one of seven banked cards
        was unservable)."""
        findings: List[str] = []
        root = self.after.root
        insights_dir = root / "insights"
        if insights_dir.is_dir():
            for path in sorted(insights_dir.rglob("*.md")):
                relative = path.relative_to(insights_dir)
                if len(relative.parts) != 1:
                    findings.append(
                        f"insights/{relative.as_posix()}: insight cards are "
                        f"flat files insights/<slug>.md"
                    )
        procedures_dir = root / "procedures"
        if procedures_dir.is_dir():
            for path in sorted(procedures_dir.rglob("*.md")):
                relative = path.relative_to(procedures_dir)
                if relative.name == "index.md" and len(relative.parts) == 1:
                    continue
                if len(relative.parts) != 2 or relative.name != "card.md":
                    findings.append(
                        f"procedures/{relative.as_posix()}: procedure cards "
                        f"live at procedures/<slug>/card.md — this file is "
                        f"invisible to the read layer"
                    )
        return findings

    def _check_plain_files(self) -> List[str]:
        """A bank holds plain files: a symbolic link in the working tree
        is a finding by name, a file's or a directory's, so the frame's
        own writes and the commit stay inside the bank."""
        root = self.after.root
        findings: List[str] = []
        for directory, subdirectories, files in os.walk(root):
            subdirectories[:] = [name for name in subdirectories if name != ".git"]
            for name in subdirectories + files:
                path = Path(directory, name)
                if path.is_symlink():
                    findings.append(
                        f"{path.relative_to(root).as_posix()}: a symbolic link; "
                        f"a bank holds plain files, so write the file itself"
                    )
        return sorted(findings)

    # ------------------------------------------------------- body contract

    def _check_body_contract(self) -> List[str]:
        """Cards written or rewritten in THIS transaction carry the three
        reader-intent sections with real substance — a card that cannot
        tell an engineer when it applies, what to do, and what it buys
        them (and why) has not finished being written. Untouched legacy
        cards pass: conformance rides each card's next edit (plus the
        seeder's capped rewrite rows), so the bank migrates incrementally
        instead of blocking every transaction on a full rewrite."""
        findings: List[str] = []
        decoys = self.after.decoy_names
        for name, card in sorted(self.after.cards.items()):
            if name in decoys:
                continue  # decoys are frozen bait — crews may not touch them
            previous = self.before.cards.get(name)
            if previous is not None and previous.body == card.body:
                continue  # untouched this transaction — legacy passes
            gaps = body_contract_gaps(card.body, self.body_floors)
            if gaps:
                findings.append(
                    f"{name}: card-template gaps — {'; '.join(gaps)} — "
                    "the body is the card an ML engineer reads cold: "
                    "`# title` / **Rule:** / Is this your situation? / "
                    "What to do / Why believe this / **Confidence:**"
                )
        return findings

    def _check_confidence_sync(self) -> List[str]:
        """The body's **Confidence:** line and reliability.plain are one
        string written by the assessor — whenever either moves (or a card
        is new), they must exist and match, so the served card can never
        show a rating the ledger does not hold."""
        findings: List[str] = []
        decoys = self.after.decoy_names
        for name, card in sorted(self.after.cards.items()):
            if name in decoys:
                continue
            previous = self.before.cards.get(name)
            plain = card.reliability.get("plain")
            if previous is not None and previous.body == card.body and \
                    previous.reliability.get("plain") == plain:
                continue  # nothing moved this transaction
            confidence = body_confidence_text(card.body)
            if confidence is None:
                continue  # template gap already reported for touched cards
            if not str(plain or "").strip():
                findings.append(
                    f"{name}: body carries **Confidence:** but "
                    f"reliability.plain is missing — the assessor writes "
                    f"one string into both"
                )
            elif " ".join(str(plain).split()) != confidence:
                findings.append(
                    f"{name}: **Confidence:** line diverges from "
                    f"reliability.plain — one string, two renderings"
                )
        return findings

    # ------------------------------------------------------ moves & decoys

    def _check_removals_are_moves(self) -> List[str]:
        findings = []
        retired_names = set(self.after.retired_cards)
        for name in sorted(set(self.before.cards) - set(self.after.cards)):
            if name not in retired_names:
                findings.append(
                    f"{name}: removed from the bank without a move to retired/ "
                    f"— retirement is a move, never a delete"
                )
        for name in sorted(set(self.before.retired_cards) - retired_names):
            findings.append(f"retired/{name}: a retired card was deleted")
        # Cards already retired before this run are frozen history: their
        # files never change again (merge founding references point INTO
        # them, so their stability is load-bearing).
        for name in sorted(set(self.before.retired_cards) & retired_names):
            before_card = self.before.retired_cards[name]
            after_card = self.after.retired_cards[name]
            if (
                before_card.frontmatter != after_card.frontmatter
                or before_card.body != after_card.body
            ):
                findings.append(
                    f"retired/{name}: modified after retirement — retired "
                    f"cards are frozen history"
                )
        return findings

    def _check_decoys_untouched(self) -> List[str]:
        findings = []
        decoys = self.before.decoy_names
        if decoys != self.after.decoy_names:
            findings.append("the decoy registry itself was modified")
        for name in sorted(decoys):
            before_card = self.before.cards.get(name)
            after_card = self.after.cards.get(name)
            if before_card is None or after_card is None:
                findings.append(f"decoy {name}: moved or removed")
            elif (
                before_card.frontmatter != after_card.frontmatter
                or before_card.body != after_card.body
            ):
                findings.append(f"decoy {name}: modified — decoys are untouchable")
        return findings

    # ------------------------------------------------------- per-card rules

    def _check_card_evolution(self, before: Card, after: Card) -> List[str]:
        findings = []
        name = after.name

        before_evidence = before.evidence
        after_evidence = after.evidence
        if after_evidence[: len(before_evidence)] != before_evidence:
            findings.append(f"{name}: evidence is append-only — existing entries changed")
        before_log = before.frontmatter.get("log") or []
        after_log = after.frontmatter.get("log") or []
        if after_log[: len(before_log)] != before_log:
            findings.append(f"{name}: log is append-only — existing entries changed")

        version_before, version_after = _version(before), _version(after)
        claim_changed = _claim_signature(before) != _claim_signature(after)
        new_log_entries = len(after_log) - len(before_log)
        if claim_changed:
            if version_after != (version_before or 0) + 1:
                findings.append(
                    f"{name}: claim-layer change without exactly one version "
                    f"bump ({version_before} -> {version_after})"
                )
            if new_log_entries != 1:
                findings.append(
                    f"{name}: claim-layer change must write exactly one log "
                    f"entry (got {new_log_entries})"
                )
        else:
            if version_after != version_before:
                findings.append(
                    f"{name}: version bumped without a claim-layer change"
                )
            if new_log_entries:
                findings.append(
                    f"{name}: log entries appended without a claim-layer change"
                )
        if version_after is not None and len(after_log) != version_after:
            findings.append(
                f"{name}: provenance version {version_after} has "
                f"{len(after_log)} log entries — one-to-one violated"
            )
        if after.state not in RELIABILITY_STATES:
            findings.append(f"{name}: reliability state {after.state!r} invalid")
        return findings

    # ---------------------------------------------------------- structural

    def _check_contradicts_symmetry(self) -> List[str]:
        findings = []
        for name, card in sorted(self.after.cards.items()):
            for other in card.frontmatter.get("contradicts") or []:
                other_card = self.after.cards.get(str(other))
                if other_card is None:
                    findings.append(
                        f"{name}: contradicts {other!r} which is not an active card"
                    )
                elif name not in [str(x) for x in
                                  (other_card.frontmatter.get("contradicts") or [])]:
                    findings.append(
                        f"{name} contradicts {other} but not vice versa — the "
                        f"edge lands on both cards"
                    )
        return findings

    def _check_supersede_shapes(self) -> List[str]:
        """MERGE/GENERALIZE successors (§3.3): parents retired + linked both
        ways; founding evidence BY REFERENCE into the parents' ledgers, never
        copied; a domain-broadening successor is born candidate with its
        probe present."""
        findings = []
        for name, card in sorted(self.after.cards.items()):
            parents = card.frontmatter.get("supersedes")
            if not parents or not isinstance(parents, list):
                continue
            parent_names = [str(p) for p in parents]
            parent_scopes = []
            for parent in parent_names:
                retired = self.after.retired_cards.get(parent)
                if retired is None:
                    findings.append(
                        f"{name}: supersedes {parent} but it is not in retired/"
                    )
                    continue
                parent_scopes.append(retired.scope)
                if retired.state not in ("superseded", "retired"):
                    findings.append(
                        f"{name}: superseded parent {parent} has state "
                        f"{retired.state!r}"
                    )
                if str(retired.frontmatter.get("superseded_by")) != name:
                    findings.append(
                        f"{name}: parent {parent} lacks the forward link "
                        f"(superseded_by) — superseded links both ways"
                    )
                referenced = any(
                    str((entry.get("source") or {}).get("ref", "")).startswith(
                        f"retired/"
                    ) and parent in str((entry.get("source") or {}).get("ref", ""))
                    for entry in card.evidence
                )
                if len(parent_names) >= 2 and not referenced:
                    findings.append(
                        f"{name}: no founding evidence references parent "
                        f"{parent}'s ledger — merge evidence is by reference, "
                        f"never copied"
                    )
            # The generalize shape: a successor claiming MORE than its parents
            # is a prediction — born candidate with its test attached.
            if card.scope == "domain" and parent_scopes and all(
                scope != "domain" for scope in parent_scopes
            ):
                if card.state != "candidate":
                    findings.append(
                        f"{name}: a generalizing successor must be born "
                        f"candidate (state is {card.state!r})"
                    )
                if not str(card.frontmatter.get("probe") or "").strip():
                    findings.append(
                        f"{name}: a generalizing successor must carry its "
                        f"unseen-coordinate probe"
                    )
        return findings

    def _check_sightings(self) -> List[str]:
        """Set semantics: additions and removals are both legal (append /
        expiry); nothing else is checkable at this layer."""
        return []


def evidence_admission_findings(
    card: Card,
    new_entries: List[Dict[str, Any]],
    store: TrajectoryStore,
    exposures: Dict[str, Dict[str, Dict[str, str]]],
) -> List[str]:
    """§5.2's three checks for each new evidence entry, mechanical layer:

    1. Source resolves — the trajectory exists in the store and the ref is in
       its inventory (or is a merge founding reference into retired/); the
       effect's quoted decimal numbers re-grep in the referenced artifact.
    2. Usage vs the record — a claimed serving/citation requires the card in
       the campaign's serving record; claimed independence requires absence.
    3. Verdict earnable — outcome verdicts carry a measured delta with a
       significance mark; `exercise` is the only sub-threshold verdict
       (v1 proxies; semantic honesty is the critic's job).
    """
    findings: List[str] = []
    for index, entry in enumerate(new_entries):
        label = f"{card.name} evidence[{index}]"
        source = entry.get("source") or {}
        trajectory = source.get("trajectory")
        ref = str(source.get("ref") or "")
        verdict = entry.get("verdict")
        usage = str(entry.get("usage") or "")
        effect = str(entry.get("effect") or "")

        if verdict not in EVIDENCE_VERDICTS:
            findings.append(f"{label}: verdict {verdict!r} invalid")
        if verdict == REPORTED_VERDICT:
            findings.append(
                f"{label}: verdict {REPORTED_VERDICT!r} is a conversion's record of a "
                f"score at a source, never a learner run's — a run writes what it measured"
            )
            continue
        if not usage.strip() or not effect.strip():
            findings.append(f"{label}: usage and effect prose are required")

        if ref.startswith("retired/"):
            pass  # merge founding reference — shape-checked by the validator
        elif not trajectory:
            findings.append(f"{label}: source.trajectory missing")
        else:
            manifest_path = store.local / str(trajectory) / "trajectory.yaml"
            if not manifest_path.is_file():
                findings.append(
                    f"{label}: trajectory {trajectory} is not in the store"
                )
            else:
                manifest = store.manifest(str(trajectory))
                inventory = manifest["inventory"]["sha256"]
                ref_path = ref.partition("#")[0]
                in_derived = (store.local / str(trajectory) / ref_path).is_file()
                if ref_path and ref_path not in inventory and not in_derived:
                    findings.append(
                        f"{label}: ref {ref_path!r} resolves in neither the "
                        f"raw inventory nor the derived view of {trajectory}"
                    )
                elif ref_path:
                    numbers = _NUMBER_PATTERN.findall(effect)
                    target = store.local / str(trajectory) / ref_path
                    if numbers and target.is_file():
                        content = target.read_text(errors="replace")
                        for number in numbers[:3]:
                            if number not in content:
                                findings.append(
                                    f"{label}: effect quotes {number} which "
                                    f"does not re-grep in {ref_path}"
                                )

            # The campaign's pull log, read back as {card: {source: level}}:
            # attribution starts at reading. A usage claim is credited to
            # the source the card was opened from (`read` or
            # `evidence-read`); a name that was only listed (`indexed`)
            # was never read, and this card lives in your own bank (`mine`).
            sources = (exposures.get(str(trajectory)) or {}).get(card.name) or {}
            read_from = {source for source, level in sources.items() if level != INDEXED_ONLY}
            others_read = sorted(source for source in read_from if source != MINE)
            claims_use = usage_claims_serving(usage)
            claims_independence = (
                usage_negates_serving(usage) or "independen" in usage.lower()
            )
            if claims_use and MINE not in read_from:
                if MINE in sources:
                    findings.append(
                        f"{label}: usage claims serving/citation but {card.name} was "
                        f"listed from your bank and never opened"
                        + (f" (it was read from {', '.join(others_read)})" if others_read else "")
                    )
                elif others_read:
                    findings.append(
                        f"{label}: usage claims serving/citation but {card.name} was "
                        f"served from {', '.join(others_read)}, not from your bank"
                    )
                else:
                    findings.append(
                        f"{label}: usage claims serving/citation but the pull log "
                        f"does not carry a read of {card.name}"
                    )
            if claims_use and MINE in read_from and others_read:
                findings.append(
                    f"{label}: {card.name} was read from your bank and from "
                    f"{', '.join(others_read)}; a citation cannot tell the copies "
                    f"apart — say which copy the campaign used, or drop the claim"
                )
            # Independence is refuted by any exposure: a name listed in
            # front of the session was not rediscovered on its own.
            if claims_independence and MINE in sources:
                findings.append(
                    f"{label}: usage claims independence but {card.name} was "
                    f"served in that campaign"
                )

        if verdict in ("confirm", "weaken", "refute"):
            if not _DELTA_PATTERN.search(effect) or not (
                "SE" in effect or "±" in effect
            ):
                findings.append(
                    f"{label}: a {verdict} verdict needs a measured delta with "
                    f"a significance mark — sub-threshold effects carry "
                    f"`exercise` only"
                )
        if verdict == "spawn" and "[" not in effect + usage:
            findings.append(
                f"{label}: a spawn verdict must name the sibling card it founds"
            )
    return findings
