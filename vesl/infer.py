"""Run the primary VESL pipeline. Accepts questions, not benchmark labels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import evidence, grounding, lora, offsets, regions, runtime, tracking
from .decision import canonical_states, decide, orders_for, reference, top_two
from .prompts import bind_propositions, original_prompt, pair_prompt
from .readout import Readout
from .utils import digest, load_rows, read, require, write_rows

WINDOW = {"tracking_half_seconds": 2.0, "tracking_max_frames": 129}
OFFSET_SCALE = 8.0


def measure(model, processor, context, row):
    local = tracking.decode(row["video"], context, WINDOW)
    anchor = local["reference_frame_id"]
    prompt = evidence.planner_prompt(row, anchor)
    text, exhausted = runtime.describe_image(
        model, processor, local["reference_image"], prompt, grounding.prefix_function, 256
    )
    if exhausted or not grounding.conforms(text):
        return {"usable": False, "reason": "PLANNER_BUDGET_OR_SCHEMA"}
    plan = evidence.parse_plan(text, local["reference_slot"], anchor)
    record, _ = evidence.measure(local["frames"], local["metadata"], plan)
    if not record["usable"]:
        return record
    descriptions = [
        regions.observe(model, processor, local["reference_image"], obj["bbox"])
        for obj in plan["entities"]
    ]
    return evidence.neutralize(record, descriptions, local["scope"])


class VESL:
    def __init__(self, model_path, weights, device):
        self.device = torch.device(device)
        self.readout = Readout(read(weights / "baseline_utility.json"))
        self.bank = read(weights / "activation_bank.json")
        require(
            all(len(self.bank["banks"][r]) == 32 for r in ("action", "temporal")),
            "Expected two 32-head source banks",
        )
        self.model, self.processor, self.states, self.letters = runtime.load_backbone(
            model_path, self.device, 20261031, weights / "verifier.pt"
        )
        self.model.eval().requires_grad_(False)

    def pair(self, context, row, candidates, entries, record=None):
        orders = orders_for(row["uid"])
        logits, hidden, hashes = [], [], []
        with lora.enabled(self.model, True):
            for order in orders:
                prompt = pair_prompt(row, candidates, order)
                if record is not None:
                    prompt = evidence.reader_prompt(prompt, record)
                prepared = runtime.add_prompt(
                    self.model, self.processor, context, prompt, self.device
                )
                with offsets.inject(self.model, entries, OFFSET_SCALE) as receipt:
                    last, scores = runtime.hidden_logits(self.model, prepared)
                require(receipt["changed_heads"] > 0, "Offset did not execute")
                logits.append(scores[self.states].tolist())
                hashes.append(digest(prompt))
                if record is None:
                    hidden.append(last.cpu().numpy())
        return {
            "orders": orders,
            "displayed_state_logits": logits,
            "canonical_states": canonical_states(logits, orders),
            "pair_prompt_sha256": hashes,
        }, hidden

    @torch.inference_mode()
    def predict(self, row):
        require(
            set(row) == {"uid", "video", "question", "choices", "task"},
            "Expected only uid, video, question, choices and task",
        )
        uid = row["uid"]
        choices = row["choices"]
        require(2 <= len(choices) <= len(self.letters), "Expected two to five choices")
        # A single global encoding is shared by every text comparison.
        with lora.enabled(self.model, False):
            context = runtime.context(
                self.model, self.processor, row, None, original_prompt(row), self.device
            )
            scores = runtime.logits(self.model, context["first"])
        prior = scores[self.letters[: len(choices)]].tolist()
        pair = top_two(prior)
        profile = offsets.temporal_profile(
            context["raw"], context["reference"]["video_grid_thw"][0].tolist()
        )
        regime, _ = offsets.route(profile, self.bank["router"])
        entries = self.bank["banks"][regime]

        # The learned readout only participates in the initial top-two decision.
        initial, hidden = self.pair(context, row, pair, entries)
        probabilities = self.readout.probabilities(np.stack(hidden), uid).tolist()
        stage = {
            "logits": initial["displayed_state_logits"],
            "utility": probabilities,
            "pair_prompt_sha256": initial["pair_prompt_sha256"],
        }
        a0 = reference(prior, stage["logits"], initial["orders"], probabilities)

        # Resolve original option references before planning or permuting challengers.
        bound, _ = bind_propositions(row)
        record = measure(self.model, self.processor, context, bound)
        checks, answer = [], a0
        if record["usable"]:
            for challenger in range(len(choices)):
                if challenger == a0:
                    continue
                check, _ = self.pair(context, bound, (a0, challenger), entries, record)
                checks.append({"challenger": challenger, **check})
            answer = decide(a0, len(choices), checks)["prediction"]
        return dict(
            uid=uid,
            frames=context["frame_ids"],
            native=pair[0],
            native_logits=prior,
            regime=regime,
            stage1=stage,
            a0=a0,
            e=record,
            available=record["usable"],
            checks=checks,
            prediction=answer,
        )


def run(args):
    method = VESL(args.model, args.weights, args.device)
    root = args.data.resolve()
    seen = set()
    for row in load_rows(args.inputs):
        require(row["uid"] not in seen, f"Duplicate input: {row['uid']}")
        seen.add(row["uid"])
        video = (root / row["video"]).resolve()
        require(video.is_relative_to(root) and video.is_file(), f"Invalid video path: {video}")
        yield method.predict({**row, "video": str(video)})
        if len(seen) % 10 == 0:
            print(f"Processed {len(seen)} questions", flush=True)
    require(bool(seen), "No questions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "weights", "data", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", required=True, help="Single device for the model, e.g. cuda:0")
    args = parser.parse_args()
    write_rows(args.out, run(args))


if __name__ == "__main__":
    main()
