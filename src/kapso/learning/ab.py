# The A/B check's arithmetic (grader-scoring §2.5); ab_run.py runs the builds.
#
# One number per task: how much better the build served the candidate bank
# scored than the build served the incumbent, as a share of the larger
# score, so tasks measured in different units weigh alike. Then one
# question: were the two banks equal, swapping them inside a pair would
# change nothing, so how many of the possible swaps do at least as well as
# what was seen? Few enough is a win; noise is never rounded to one.

from itertools import product
from typing import Any, Dict, List, Optional


def relative_difference(candidate: Optional[float], incumbent: Optional[float], maximize: bool) -> float:
    """The candidate's gain as a share of the larger score, positive when
    it did better. A build that delivered nothing (None) lost all of it."""
    if candidate is None or incumbent is None:
        return float(candidate is not None) - float(incumbent is not None)
    larger = max(abs(candidate), abs(incumbent))
    if larger == 0:
        return 0.0
    difference = (candidate - incumbent) / larger
    return difference if maximize else -difference


def chance_of(differences: List[float]) -> float:
    """The share of the ways to swap the two banks inside the pairs whose
    total is at least the one seen: how often equal banks look this good."""
    seen = sum(differences) - 1e-12
    totals = [
        sum(sign * difference for sign, difference in zip(signs, differences))
        for signs in product((1, -1), repeat=len(differences))
    ]
    return sum(total >= seen for total in totals) / len(totals)


def require_enough_pairs(count: int, rule: Dict[str, Any]) -> None:
    """Refused before any build starts: fewer tasks than the rule asks, or
    so few that not even a clean sweep could count as a win."""
    if count < rule["pairs"]:
        raise ValueError(f"{count} task(s) listed; learning.ab.pairs asks for at least {rule['pairs']}")
    if 0.5 ** count > rule["false_win_rate"]:
        raise ValueError(
            f"{count} task(s) can never show a win at learning.ab.false_win_rate {rule['false_win_rate']}: "
            f"equal banks sweep them {0.5 ** count:.1%} of the time"
        )


def ab_verdict(pairs: List[Dict[str, Any]], rule: Dict[str, Any]) -> Dict[str, Any]:
    """Judge a finished set of pairs, each {candidate, incumbent, maximize}:
    the two validation scores and their direction. `rule` is the config's
    `pairs` and `false_win_rate`."""
    require_enough_pairs(len(pairs), rule)
    differences = [relative_difference(pair["candidate"], pair["incumbent"], pair["maximize"]) for pair in pairs]
    chance = chance_of(differences)
    if chance <= rule["false_win_rate"]:
        verdict = "win"
    elif chance_of([-difference for difference in differences]) <= rule["false_win_rate"]:
        verdict = "regression"
    else:
        verdict = "within-noise"
    return {"verdict": verdict, "chance": chance, "differences": differences}
