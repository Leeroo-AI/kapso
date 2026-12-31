# The A/B check's arithmetic (grader-scoring §2.5): what counts as a win.
# Each test is a way a promotion could be wrong: noise called a win, one
# task's units outweighing the rest, a dead build dropped from the count.

import pytest

from kapso.learning.ab import ab_verdict

RULE = {"pairs": 6, "false_win_rate": 0.02}


def pair(candidate, incumbent, maximize=True):
    return {"candidate": candidate, "incumbent": incumbent, "maximize": maximize}


def gains(*differences):
    return [pair(0.7 + difference, 0.7) for difference in differences]


def test_six_tasks_win_only_when_all_six_improve():
    assert ab_verdict(gains(.02, .01, .03, .02, .01, .005), RULE)["verdict"] == "win"
    assert ab_verdict(gains(.02, .01, .03, .02, .01, -.001), RULE)["verdict"] == "within-noise"
    assert ab_verdict(gains(-.02, -.01, -.03, -.02, -.01, -.005), RULE)["verdict"] == "regression"
    assert ab_verdict(gains(0, 0, 0, 0, 0, 0), RULE)["verdict"] == "within-noise"


def test_eight_tasks_leave_room_for_one_small_loss():
    seven = (.02, .01, .03, .02, .01, .015, .025)
    assert ab_verdict(gains(*seven, -.001), RULE)["verdict"] == "win"
    assert ab_verdict(gains(*seven, -.03), RULE)["verdict"] == "within-noise"


def test_tasks_in_different_units_weigh_alike():
    # An error metric in the tens and five rates: as raw differences the
    # 0.4 would drown the 0.02s; as shares all six are gains.
    rates = [pair(.72, .70), pair(.83, .81), pair(.66, .64), pair(.91, .89), pair(.56, .54)]
    judged = ab_verdict([*rates, pair(13.8, 14.2, maximize=False)], RULE)
    assert judged["verdict"] == "win"
    assert all(0 < difference < 0.04 for difference in judged["differences"])


def test_a_build_that_delivered_nothing_is_a_loss_never_dropped():
    pairs = gains(.02, .01, .03, .02, .01, .005)
    pairs[2]["candidate"] = None
    judged = ab_verdict(pairs, RULE)
    assert judged["verdict"] == "within-noise" and judged["differences"][2] == -1.0
    pairs[2]["incumbent"] = None
    assert ab_verdict(pairs, RULE)["differences"][2] == 0.0


def test_too_few_tasks_are_refused_not_judged():
    with pytest.raises(ValueError, match="asks for at least 6"):
        ab_verdict(gains(.02, .01), RULE)
    with pytest.raises(ValueError, match="can never show a win"):
        ab_verdict(gains(.02, .01, .03, .02, .01), {**RULE, "pairs": 5})
