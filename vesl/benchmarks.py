"""Build label-separated MC inputs from the three original benchmark releases."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .utils import read, require, write_rows, write_json

TASKS = {"VidHal": 1000, "VH": 1952, "MH-C": 1200, "MH-P": 2400}
VH_CATEGORIES = (
    "object_relation",
    "temporal",
    "semantic_detail",
    "external_factual",
    "external_nonfactual",
)


def frame_ids(total, task):
    require(total > 0 and task in TASKS, "Invalid video or task")
    if task == "VidHal":
        # VidHal's middle sampling rounds the segment offset BEFORE adding half a segment.
        step = (total - 1) / 32
        return [int(step / 2 + round(i * step)) for i in range(32)]
    count = min(total, 32) if task in {"MH-C", "MH-P"} else 32
    return [int((i + 0.5) * total / count) for i in range(count)]


def binary(answer):
    return ("yes", "no").index(answer.strip().rstrip(".").casefold())


def vidhal(root):
    folder = root / "VidHal" / "vidhal"
    options = read(folder / "options.json")
    question = "Watch the video provided, and choose the option whose caption describes the video most accurately."
    for row in sorted(read(folder / "annotations.json"), key=lambda r: r["video"]):
        name = row["video"]
        order = [options[name][k] for k in "ABC"]
        require(sorted(order) == ["1", "2", "3"], "Invalid VidHal caption permutation")
        yield (
            f"vidhal:{name}",
            "VidHal",
            f"vidhal:{name}",
            None,
            folder / "videos" / (name + ".mp4"),
            question,
            [row["captions"][k] for k in order],
            order.index("1"),
        )


def videohallucer(root):
    base = root / "VideoHallucer" / "videohallucer_datasets"
    for category in sorted(VH_CATEGORIES):
        folder = base / category
        for index, row in enumerate(read(folder / (category + ".json"))):
            unit = f"videohallucer:{category}:{index:04d}"
            for arm in ("basic", "hallucination"):
                qa = row[arm]
                yield (
                    f"{unit}:{arm}",
                    "VH",
                    unit,
                    category,
                    folder / "videos" / qa["video"],
                    qa["question"],
                    ["Yes.", "No."],
                    binary(qa["answer"]),
                )


def mhbench(root):
    folder = root / "MHBench"
    pairs = defaultdict(list)
    for item in read(folder / "discrimination.json"):
        pairs[item["id"]].append(item)
    for item in read(folder / "classification.json"):
        unit = f"mhbench:{int(item['id']):04d}"
        video = folder / "videos" / (item["video_id"] + ".mp4")
        yield (
            unit + ":classification",
            "MH-C",
            unit,
            None,
            video,
            item["question"],
            [item["options"][k] for k in "ABC"],
            "ABC".index(item["answer"]),
        )
        questions = pairs.pop(item["id"])
        require(len(questions) == 2, f"Missing MHBench pair: {unit}")
        for q in sorted(questions, key=lambda r: r["dis_id"]):
            yield (
                f"{unit}:discrimination:{int(q['dis_id'])}",
                "MH-P",
                unit,
                None,
                video,
                q["dis_question"],
                ["yes", "no"],
                binary(q["dis_answer"]),
            )
    require(not pairs, "Unpaired MHBench entries")


def build(root):
    root = Path(root).resolve()
    inputs, gold = [], {}
    for source in (vidhal, videohallucer, mhbench):
        for uid, task, unit, category, path, question, choices, index in source(root):
            path = path.resolve()
            require(
                path.is_relative_to(root) and path.is_file(), f"Missing or external video: {path}"
            )
            require(uid not in gold and 0 <= index < len(choices), f"Invalid row: {uid}")
            inputs.append(
                dict(
                    uid=uid,
                    task=task,
                    video=str(path.relative_to(root)),
                    question=question,
                    choices=choices,
                )
            )
            gold[uid] = dict(task=task, category=category, unit=unit, gold=index)
    require(Counter(r["task"] for r in inputs) == TASKS, "Benchmark coverage mismatch")
    return inputs, gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs, gold = build(args.data)
    write_rows(args.out / "inputs.jsonl", inputs)
    write_json(args.out / "gold.json", gold)
    print(f"Prepared {len(inputs)} endpoints in {args.out}")


if __name__ == "__main__":
    main()
