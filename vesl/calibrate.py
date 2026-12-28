"""Fit the two source-only components used with a trained verifier."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import lora, offsets, runtime
from .decision import RECOVERY_THRESHOLD, orders_for, top_two
from .prompts import original_prompt, pair_prompt
from .utils import digest, load_rows, read, require, write_json

# This string is part of the original deterministic source ordering.
SEED = "task_aligned_evidence_20261024"
LAYERS = list(range(3, 32, 4))


def frame_plans(row, spec):
    total, fps = spec["total_frames"], spec["fps"]
    require(total >= 32 and fps > 0, "Invalid source video geometry")
    spans = [
        (max(0.0, a - 0.5), min(spec["duration"], b + 0.5)) for a, b in row["evidence_seconds"]
    ]
    require(spans and all(a <= b for a, b in spans), "Missing/invalid source evidence spans")

    def inside(index):
        return any(a <= index / fps <= b for a, b in spans)

    normal = [min(total - 1, int((i + 0.5) * total / 32)) for i in range(32)]
    available = [i for i in range(total) if not inside(i)]
    if sum(inside(i) for i in normal) < 2 or len(available) < 32:
        return None
    deleted = [
        available[min(len(available) - 1, int((i + 0.5) * len(available) / 32))] for i in range(32)
    ]
    require(
        len(set(deleted)) == 32
        and deleted == sorted(deleted)
        and not any(inside(i) for i in deleted),
        "Invalid source evidence-reduced frame plan",
    )
    return {"normal": normal, "deleted": deleted}


def source_selection(rows, media):
    pool = []
    for row in rows:
        if (
            row["interface"] != "qa_top2"
            or row["variant"] != "direct"
            or row["state"] not in (0, 1)
        ):
            continue
        if not row["source_uid"].startswith("nextqa:"):
            continue
        plans = frame_plans(row, media[row["video"]])
        if plans is None:
            continue
        require(
            row["context"].startswith("Question: ") and len(row["candidates"]) == 2,
            "Source QA schema changed",
        )
        pool.append(
            {
                "uid": row["uid"],
                "source_uid": row["source_uid"],
                "dataset": "NExT-GQA",
                "question": row["context"].removeprefix("Question: "),
                "choices": row["candidates"],
                "source_state": row["state"],
                "video": row["video"],
                "isolation_group": row["isolation_group"],
                "evidence_seconds": row["evidence_seconds"],
                "frame_plans": plans,
                "media": media[row["video"]],
            }
        )
    selected, used = [], set()
    # Select the scarcer runner-correct group first; every chosen video stays unique.
    for state in (1, 0):
        candidates = sorted(
            [r for r in pool if r["source_state"] == state],
            key=lambda r: digest([SEED, "source", r["uid"]]),
        )
        count = 0
        for row in candidates:
            if row["isolation_group"] in used:
                continue
            selected.append(row)
            used.add(row["isolation_group"])
            count += 1
            if count == 64:
                break
        require(count == 64, "Insufficient unique annotated source examples")
    return sorted(selected, key=lambda r: digest([SEED, "source_order", r["uid"]]))


def fit_bank(examples, router):
    """Balance both source states within each regime before ranking attention heads."""
    banks = {}
    for regime in ("action", "temporal"):
        pool = [(r, v) for r, v in examples if offsets.route(v["profile"], router)[0] == regime]
        per_state = {
            state: [(r, v) for r, v in pool if r["source_state"] == state] for state in (0, 1)
        }
        count = min(len(v) for v in per_state.values())
        fallback = count < 2
        if fallback:
            chosen = examples
        else:
            chosen = []
            for state in (0, 1):
                chosen += sorted(
                    per_state[state], key=lambda pair: digest([SEED, regime, pair[0]["uid"]])
                )[:count]
        # Order averaging precedes head ranking; source state balancing cannot use target answers.
        normal = np.stack([v["normal"].mean(0, dtype=np.float64) for _, v in chosen])
        deleted = np.stack([v["deleted"].mean(0, dtype=np.float64) for _, v in chosen])
        banks[regime] = offsets.build_entries(normal, deleted, LAYERS, 32)
    return {"router": router, "banks": banks}


@torch.inference_mode()
def contrast(model, processor, row, device):
    """Capture full-attention inputs in a normal and a time-deleted 32-frame view."""
    prompts = [pair_prompt(row, (0, 1), order) for order in orders_for(row["uid"])]
    result = {}
    with lora.enabled(model, True):
        for view in ("normal", "deleted"):
            source = {**row, "frame_ids": row["frame_plans"][view]}
            # The bank uses the target-style selective decode clock, not a training manifest duration.
            ctx = runtime.context(model, processor, source, None, prompts[0], device)
            grid = ctx["reference"]["video_grid_thw"][0].tolist()
            if view == "normal":
                expected_grid = grid
                result["profile"] = offsets.temporal_profile(ctx["raw"], grid)
            else:
                require(grid == expected_grid, "Contrast changed the visual budget")
            readings = []
            for prepared in (
                ctx["first"],
                runtime.add_prompt(model, processor, ctx, prompts[1], device),
            ):
                with offsets.capture(model) as heads:
                    runtime.hidden_logits(model, prepared)
                readings.append(np.stack([heads[layer] for layer in LAYERS]))
            result[view] = np.stack(readings)
    return row, result


CAPTION_PROMPT = (
    "Describe the main subjects, actions and scenes in this video in one concise "
    "paragraph. Include only details supported by the visible video."
)


def source_decode(row, count):
    from decord import VideoReader, cpu

    reader = VideoReader(row["video"], ctx=cpu(0), num_threads=1, fault_tol=0)
    require(len(reader) >= 2 and count % 2 == 0, "Source video is empty")
    indices = [min(len(reader) - 1, int((i + 0.5) * len(reader) / count)) for i in range(count)]
    frames = reader.get_batch(indices).asnumpy()
    fps = float(reader.get_avg_fps())
    require(np.isfinite(fps) and fps > 0, "Invalid source frame rate")
    metadata = {
        "total_num_frames": len(reader),
        "fps": fps,
        "width": frames.shape[2],
        "height": frames.shape[1],
        "duration": len(reader) / fps,
        "frames_indices": indices,
        "video_backend": "decord-selective",
    }
    return frames, metadata


def source_inputs(processor, frames, metadata, caption, device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "text", "text": CAPTION_PROMPT},
            ],
        },
        {"role": "assistant", "content": caption},
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"do_sample_frames": False, "video_metadata": [metadata]},
    ).to(device)


@torch.inference_mode()
def routing_profile(model, processor, row, device):
    if "profile" in row:
        return row["profile"]
    frames, meta = source_decode(row, 32)
    value = source_inputs(processor, frames, meta, row["caption"], device)
    grid = value["video_grid_thw"]
    raw = torch.cat(
        model.model.get_video_features(
            value["pixel_values_videos"], grid, return_dict=True
        ).pooler_output
    )
    return offsets.temporal_profile(raw, grid[0].tolist())


@torch.inference_mode()
def utility_hidden(model, processor, letters, row, spec, device):
    with lora.enabled(model, False):
        ctx = runtime.context(model, processor, row, spec, original_prompt(row), device)
        raw = runtime.logits(model, ctx["first"])[letters[: len(row["choices"])]]
        pair = top_two(raw.tolist())
    values = []
    with lora.enabled(model, True):
        for order in orders_for(row["uid"]):
            prompt = pair_prompt(row, pair, order)
            prepared = runtime.add_prompt(model, processor, ctx, prompt, device)
            hidden, _ = runtime.hidden_logits(model, prepared)
            values.append(hidden.cpu().numpy())
    # Mirror the source hidden cache precision.
    return np.asarray(values, dtype=np.float16)


def fit_utility(rows, labels, hidden):
    from sklearn.linear_model import LogisticRegression

    ordered = []
    for row in rows:
        state = labels[row["uid"]]["source_state"]
        require(state in (0, 1, 2), "Invalid source label")
        for order in orders_for(row["uid"]):
            ordered.append(2 if state == 2 else order.index(state))
    x = np.asarray(hidden, dtype=np.float32).reshape(len(rows) * 2, 4096)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(x).all() and np.all(norms > 0), "Invalid source representations")
    probe = LogisticRegression(C=0.01, solver="lbfgs", max_iter=300, random_state=261012)
    probe.fit(x / norms, ordered)
    require(probe.classes_.tolist() == [0, 1, 2], "Missing source class")
    # Keep the published operating point. No target labels or threshold search.
    return {
        "classes": probe.classes_.tolist(),
        "coef": probe.coef_.tolist(),
        "intercept": probe.intercept_.tolist(),
        "hidden_normalization": "row_l2",
        "order_combination": "minimum_canonical_probability",
        "recover": {"enabled": True, "threshold": RECOVERY_THRESHOLD},
        "revert": {"enabled": False, "threshold": 0.95},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("utility", "bank"))
    for name in ("model", "verifier", "rows", "media", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--labels", type=Path, help="Source utility labels")
    parser.add_argument("--routing", type=Path, help="Source router input manifest")
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    utility = args.component == "utility"
    if (utility and not args.labels) or (not utility and not args.routing):
        parser.error("utility needs --labels; bank needs --routing")
    require(not args.out.exists(), "Choose a new file for this component")
    media = read(args.media)
    source = list(load_rows(args.rows))
    device = torch.device(args.device)
    if utility:
        rows = [r for r in source if r["split"] == "train"]
        labels = read(args.labels)
        require(
            len(rows) == 1795 and set(labels) == {r["uid"] for r in rows}, "Utility split mismatch"
        )
    else:
        rows = source_selection(source, media)
        examples = read(args.routing)["rows"]
        require(len(examples) == 64, "Expected 64 source routing examples")
    require(not any("task" in r for r in rows), "Expected source data")
    model, processor, _, letters = runtime.load_backbone(args.model, device, 261012, args.verifier)
    model.eval().requires_grad_(False)
    if utility:
        hidden = [
            utility_hidden(model, processor, letters, r, media[r["video"]], device) for r in rows
        ]
        result = fit_utility(rows, labels, hidden)
    else:
        profiles = [routing_profile(model, processor, r, device) for r in examples]
        router = offsets.router(profiles, [r["regime"] for r in examples])
        result = fit_bank([contrast(model, processor, row, device) for row in rows], router)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
