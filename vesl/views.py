"""Recreate the source views; these are not benchmark evaluation examples."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .decision import top_two
from .utils import digest, load_rows, read, require, write_rows

ALLOWED_STRUCTURES = ("binary_claim", "complementary_pair")
STRUCTURED_QUOTAS = {
    "HowToChange": 683,
    "NExT-GQA": 683,
    "STAR": 682,
}


def stable(rows):
    return sorted(rows, key=lambda row: (digest(row["uid"]), row["uid"]))


def warmup_rows(rows):
    pool = stable([r for r in rows if r["role"] in {"expert_train", "reader_train"}])
    require(len(pool) >= 2048, "Need at least 2048 eligible source QA examples")
    return pool[:2048]


def qa_direct_rows(rows, manifests):
    selected = warmup_rows(rows)
    require(
        {row["uid"] for row in selected} == set(manifests),
        "Warm-start IDs and native logits differ",
    )
    result = []
    for row in selected:
        manifest = manifests[row["uid"]]
        logits = manifest["native_logits"]
        pair = list(top_two(logits))
        state = pair.index(row["answer_index"]) if row["answer_index"] in pair else 2
        result.append(
            {
                "uid": "qa-direct:" + row["uid"],
                "source_uid": row["uid"],
                "interface": "qa_top2",
                "variant": "direct",
                "context": "Question: " + row["question"],
                "candidates": [row["choices"][index] for index in pair],
                "state": state,
                "video": row["video"],
                "isolation_group": row["isolation_component"],
                "native_pair": pair,
                "native_logits": logits,
                "answer_index": row["answer_index"],
                "evidence_seconds": row["evidence_seconds"],
            }
        )
    return result


def outside_evidence_frames(row, media):
    spec = media[row["video"]]
    fps, total = spec["fps"], spec["total_frames"]
    spans = [
        (max(0.0, start - 0.5), min(spec["duration"], end + 0.5))
        for start, end in row["evidence_seconds"]
    ]
    available = [
        index
        for index in range(total)
        if not any(start <= index / fps <= end for start, end in spans)
    ]
    if len(available) < 32:
        return None
    count = 32
    return [
        available[min(len(available) - 1, int((index + 0.5) * len(available) / count))]
        for index in range(count)
    ]


def qa_unknown_rows(direct, media):
    candidates = []
    for row in direct:
        indices = outside_evidence_frames(row, media)
        if indices is not None and len(indices) == len(set(indices)):
            candidates.append((row, indices))
    candidates.sort(key=lambda value: (digest("deleted:" + value[0]["uid"]), value[0]["uid"]))
    require(len(candidates) >= 1024, "Insufficient evidence-deletion candidates")
    result = []
    for row, indices in candidates[:1024]:
        result.append(
            {
                **{key: value for key, value in row.items() if key not in ("state", "uid")},
                "uid": "qa-unknown:" + row["source_uid"],
                "state": 2,
                "variant": "evidence_deleted",
                "frame_ids": indices,
            }
        )
    return result


def structured_row(row, uid_prefix="structured-direct"):
    require(
        len(row["assignments"]) == 2 and row["gold"] in (0, 1), "Structured source is not binary"
    )
    return {
        "uid": uid_prefix + ":" + row["uid"],
        "source_uid": row["uid"],
        "interface": "structured_event",
        "variant": "direct",
        "context": row["context"],
        "candidates": row["assignments"],
        "state": row["gold"],
        "video": row["video"],
        "isolation_group": row["isolation_group"],
        "dataset": row["dataset"],
        "structure": row["structure"],
    }


def structured_direct_rows(rows):
    result = []
    for dataset, count in STRUCTURED_QUOTAS.items():
        pool = stable(
            [
                row
                for row in rows
                if row["dataset"] == dataset
                and row["structure"] in ALLOWED_STRUCTURES
                and len(row["assignments"]) == 2
            ]
        )
        require(len(pool) >= count, "Structured quota unavailable: " + dataset)
        result.extend(structured_row(row) for row in pool[:count])
    require(len(result) == 2048, "Structured training inventory changed")
    return stable(result)


def mismatched_rows(direct, count, prefix):
    selected = stable(direct)[:count]
    pools = defaultdict(list)
    for row in direct:
        pools[(row["dataset"], row["structure"])].append(row)
    result = []
    for row in selected:
        pool = stable(pools[(row["dataset"], row["structure"])])
        position = next(index for index, value in enumerate(pool) if value["uid"] == row["uid"])
        donor = next(
            pool[(position + offset) % len(pool)]
            for offset in range(1, len(pool))
            if pool[(position + offset) % len(pool)]["isolation_group"] != row["isolation_group"]
        )
        result.append(
            {
                **row,
                "uid": prefix + ":" + row["source_uid"],
                "state": 2,
                "variant": "video_mismatch",
                "video": donor["video"],
                "isolation_group": donor["isolation_group"],
                "query_isolation_group": row["isolation_group"],
                "donor_uid": donor["source_uid"],
            }
        )
    return result


def build(qa, media, episodes, manifests):
    direct = qa_direct_rows(qa, manifests)
    structured = structured_direct_rows(episodes)
    train = stable(
        direct
        + structured
        + qa_unknown_rows(direct, media)
        + mismatched_rows(structured, 1024, "structured-unknown")
    )
    require(len(train) == len({r["uid"] for r in train}) == 6144, "Invalid view inventory")
    return train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("qa", "media", "episodes", "native", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    rows = build(read(args.qa), read(args.media), list(load_rows(args.episodes)), read(args.native))
    write_rows(args.out, rows)
    print("Training views by variant and state:", Counter((r["variant"], r["state"]) for r in rows))


if __name__ == "__main__":
    main()
