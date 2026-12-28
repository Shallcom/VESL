"""Score complete, UID-aligned predictions. No model, video or CUDA required."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from .benchmarks import TASKS, VH_CATEGORIES
from .decision import replay
from .utils import load_rows, read, require, write_json


def metrics(predictions, gold):
    require(predictions.keys() == gold.keys(), "Prediction and gold UID sets differ")
    groups = defaultdict(list)
    classes = Counter()
    for uid, info in gold.items():
        task, label, pred = info["task"], info["gold"], predictions[uid]
        count = 3 if task in ("VidHal", "MH-C") else 2
        require(
            task in TASKS and all(type(a) is int and 0 <= a < count for a in (label, pred)),
            f"Invalid choice for {uid}",
        )
        group = info["category"] if task == "VH" else task
        require(task != "VH" or group in VH_CATEGORIES, f"Invalid VH category: {group}")
        groups[group, info["unit"]].append(label == pred)
        if task == "MH-C":
            classes[label, pred] += 1
    per_group = defaultdict(list)
    for (group, unit), flags in groups.items():
        require(len(flags) == (1 if group in ("VidHal", "MH-C") else 2), f"Incomplete unit: {unit}")
        per_group[group].append(all(flags))
    require(set(per_group) == set(VH_CATEGORIES) | {"VidHal", "MH-C", "MH-P"}, "Missing metric")
    # Report proportions, not already rounded percentages.
    scores = {k: mean(per_group[k]) for k in ("VidHal", "MH-C", "MH-P")}
    scores["VH"] = mean(mean(per_group[k]) for k in VH_CATEGORIES)
    f1 = []
    for i in range(3):
        den = sum(classes[i, j] + classes[j, i] for j in range(3))
        f1.append(2 * classes[i, i] / den if den else 0.0)
    scores["MH-C_macro_F1"] = mean(f1)
    return scores


def evaluate(rows, gold, verify=False):
    values = {name: {} for name in ("native", "a0", "prediction")}
    for row in rows:
        uid = row["uid"]
        require(
            uid not in values["prediction"] and uid in gold, f"Unexpected or duplicate ID: {uid}"
        )
        if verify:
            require(replay(row) == row["prediction"], f"Final replay mismatch: {uid}")
        for name, table in values.items():
            table[uid] = row[name]
    require(Counter(v["task"] for v in gold.values()) == TASKS, "Expected all four complete tasks")
    categories = Counter(v["category"] for v in gold.values() if v["task"] == "VH")
    require(
        categories == {k: (352 if k == "temporal" else 400) for k in VH_CATEGORIES},
        "Unexpected VideoHallucer category counts",
    )
    return {name: metrics(preds, gold) for name, preds in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--replay", action="store_true", help="Also check both decisions from saved scores"
    )
    args = parser.parse_args()
    results = evaluate(load_rows(args.predictions), read(args.gold), args.replay)
    if args.out:
        write_json(args.out, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
