"""Frozen text templates. Keep literal options at stage one; bind references at stage two."""

import hashlib
import re


def pair_order(uid, reverse=False):
    swap = int(hashlib.sha256(uid.encode()).hexdigest(), 16) & 1
    if reverse:
        swap ^= 1
    return (1, 0) if swap else (0, 1)


def bind_propositions(row):
    """Resolve explicit original-option references before displaying pair labels."""
    pattern = re.compile(
        r"neither(?:\s+action)?\s+([A-Z])\s+nor(?:\s+action)?\s+([A-Z])\s+(?:happened|occurred)\.?",
        re.I,
    )
    choices, expanded = list(row["choices"]), []

    def resolve(index, active):
        if index in active:
            raise ValueError("Cyclic original-option reference")
        match = pattern.fullmatch(choices[index].strip())
        if match is None:
            return choices[index]
        refs = [ord(v.upper()) - ord("A") for v in match.groups()]
        if any(not 0 <= r < len(choices) for r in refs):
            raise ValueError("Original-option reference outside available choices")
        texts = [resolve(r, active | {index}) for r in refs]
        return "Neither of the following actions happened: [%s]; [%s]." % tuple(texts)

    bound = [resolve(i, set()) for i in range(len(choices))]
    expanded = [i for i, (a, b) in enumerate(zip(choices, bound)) if a != b]
    return {**row, "choices": bound}, {
        "expanded_original_indices": expanded,
        "bound_choices": bound,
        "original_choice_order_preserved": True,
    }


def motion_prompt(row):
    instruction = (
        "Carefully watch the video and pay attention to the cause and sequence "
        "of events, the detail and movement of objects, and the action and pose "
        "of persons. Based on your observations, select the best option that "
        "accurately addresses the question."
    )
    options = "\n".join(
        "(%s) %s" % (chr(65 + index), text) for index, text in enumerate(row["choices"])
    )
    return "%s\nQuestion:%s\nOptions:\n%s\nBest option:(" % (instruction, row["question"], options)


def original_prompt(row):
    if row.get("task") in {"MH-C", "MH-P"}:
        return motion_prompt(row)
    return (
        row["question"]
        + "\n"
        + "\n".join("%s. %s" % (chr(65 + index), text) for index, text in enumerate(row["choices"]))
        + "\nAnswer with only the letter of the correct option."
    )


def pair_prompt(row, pair, order):
    return (
        "Determine the video evidence state for these two candidate answers. "
        "Use only visibly supported events, participants, objects, and temporal order.\n"
        "Evidence query:\nQuestion: "
        + row["question"]
        + "\nCandidate A: "
        + row["choices"][pair[order[0]]]
        + "\nCandidate B: "
        + row["choices"][pair[order[1]]]
        + "\nReply with only A if A is supported, B if B is supported, or U if "
        "the visible video evidence is insufficient to support either."
    )


def train_prompt(row, order):
    if sorted(order) != [0, 1] or len(row["candidates"]) != 2:
        raise ValueError("Invalid two-candidate row")
    return (
        "Determine the video evidence state for these two candidate answers. "
        "Use only visibly supported events, participants, objects, and temporal order.\n"
        "Evidence query:\n"
        + row["context"]
        + "\nCandidate A: "
        + row["candidates"][order[0]]
        + "\nCandidate B: "
        + row["candidates"][order[1]]
        + "\nReply with only A if A is supported, B if B is supported, or U if "
        "the visible video evidence is insufficient to support either."
    )


def warmup_prompt(row, order):
    if len(order) != 2 or any(index < 0 or index >= len(row["choices"]) for index in order):
        raise ValueError("Invalid candidate order")
    return (
        "Decide which candidate answer is factually supported by the video. "
        "Judge the observed event, participants, objects, and temporal order; "
        "do not choose from plausibility alone.\nQuestion: "
        + row["question"]
        + "\nCandidate A: "
        + row["choices"][order[0]]
        + "\nCandidate B: "
        + row["choices"][order[1]]
        + "\nAnswer with only A or B."
    )
