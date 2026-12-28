"""Two-stage decision rules, also usable for CPU-only replay of saved logits."""

import math

from .prompts import pair_order
from .utils import require

RECOVERY_THRESHOLD = 0.47


def orders_for(uid):
    return [list(pair_order(uid, reverse)) for reverse in (False, True)]


def top_two(scores):
    require(2 <= len(scores) <= 5 and all(map(math.isfinite, scores)), "Invalid option scores")
    return sorted(range(len(scores)), key=lambda i: -scores[i])[:2]


def reference(native_logits, displayed, orders, utility):
    """The original first pass uses canonical argmax, unlike the strict final pass."""
    first, runner = top_two(native_logits)
    require(
        len(displayed) == len(utility) == 2 and sorted(map(tuple, orders)) == [(0, 1), (1, 0)],
        "Need both orders and both source utility outputs",
    )
    agree = True
    for logits, order, probs in zip(displayed, orders, utility, strict=True):
        require(
            len(logits) == len(probs) == 3
            and all(map(math.isfinite, logits))
            and all(0 <= x <= 1 for x in probs),
            "Invalid reference scores",
        )
        aligned = [logits[order.index(0)], logits[order.index(1)], logits[2]]
        agree &= max(range(3), key=aligned.__getitem__) == 1
    recover = min(row[1] for row in utility)
    return runner if agree or recover >= RECOVERY_THRESHOLD else first


def canonical_states(displayed, orders):
    if len(displayed) != 2 or sorted(map(tuple, orders)) != [(0, 1), (1, 0)]:
        raise ValueError("Both reversed candidate orders are required")
    result = []
    for values, order in zip(displayed, orders):
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError("Invalid A/B/U evidence logits")
        canonical = [values[order.index(0)], values[order.index(1)], values[2]]
        maximum = max(canonical)
        result.append(canonical.index(maximum) if canonical.count(maximum) == 1 else 2)
    return result


def decide(parent, choice_count, checks):
    if type(parent) is not int or not 0 <= parent < choice_count:
        raise ValueError("Invalid reference index")
    challengers = [v["challenger"] for v in checks]
    if sorted(challengers) != [i for i in range(choice_count) if i != parent]:
        raise ValueError("Every original alternative must be checked exactly once")
    supported = []
    for check in checks:
        states = canonical_states(check["displayed_state_logits"], check["orders"])
        if states != check["canonical_states"]:
            raise ValueError("Saved evidence state replay differs")
        if states == [1, 1]:
            supported.append(check["challenger"])
    prediction = supported[0] if len(supported) == 1 else parent
    return {
        "prediction": prediction,
        "parent": parent,
        "supported_challengers": supported,
        "switched": prediction != parent,
    }


def replay(row):
    stage = row["stage1"]
    orders = orders_for(row["uid"])
    require(top_two(row["native_logits"])[0] == row["native"], "Native index differs from logits")
    a0 = reference(row["native_logits"], stage["logits"], orders, stage["utility"])
    require(a0 == row["a0"], "Inconsistent reference for " + row["uid"])
    if "e" in row:
        require(row["available"] == row["e"]["usable"], "Inconsistent record availability")
    if not row["available"]:
        require(not row["checks"], "No comparisons allowed for an unavailable record")
        return a0
    require(
        all([list(o) for o in c["orders"]] == orders for c in row["checks"]),
        "Unexpected display order",
    )
    return decide(a0, len(row["native_logits"]), row["checks"])["prediction"]
