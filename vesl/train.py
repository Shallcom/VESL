"""Pairwise warm start and three-state training on source data only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import lora, runtime
from .decision import orders_for
from .prompts import original_prompt, pair_order, train_prompt, warmup_prompt
from .utils import digest, load_rows, read, require, write_json
from .views import warmup_rows

UNKNOWN = 2
ACCUMULATE = 4
MARGIN = 0.5
MARGIN_WEIGHT = 0.1
TOKEN_WEIGHT = 0.1
CONSISTENCY_WEIGHT = 0.25


def target_token(state, order):
    if state == UNKNOWN:
        return UNKNOWN
    if state not in (0, 1):
        raise ValueError("Invalid canonical evidence state")
    return order.index(state)


def canonical_logits(displayed, order):
    if displayed.shape != (3,) or sorted(order) != [0, 1]:
        raise ValueError("Invalid three-state logits")
    return torch.stack((displayed[order.index(0)], displayed[order.index(1)], displayed[UNKNOWN]))


def state_loss(scores, order, state, state_ids):
    displayed = scores[state_ids]
    target = target_token(state, order)
    target_tensor = torch.tensor([target], device=displayed.device)
    conditional = F.cross_entropy(displayed.unsqueeze(0), target_tensor)
    full = F.cross_entropy(scores.unsqueeze(0), state_ids[target].view(1))
    canonical = canonical_logits(displayed, order)
    other = torch.cat((canonical[:state], canonical[state + 1 :]))
    margin = canonical[state] - other.max()
    margin_loss = F.relu(MARGIN - margin)
    classification = conditional + TOKEN_WEIGHT * full
    return (
        classification + MARGIN_WEIGHT * margin_loss,
        classification,
        margin_loss,
        canonical,
        margin,
    )


def stop_gradient_symmetric_kl(teacher, student):
    log_p = F.log_softmax(teacher.detach(), dim=0)
    log_q = F.log_softmax(student, dim=0)
    p, q = log_p.exp(), log_q.exp()
    return 0.5 * (torch.sum(p * (log_p - log_q)) + torch.sum(q * (log_q - log_p)))


def train_example(model, processor, state_ids, row, spec, device, backward_scale):
    orders = orders_for(row["uid"])
    with lora.enabled(model, False), torch.no_grad():
        context = runtime.context(model, processor, row, spec, train_prompt(row, orders[0]), device)

    model.model.language_model.train()
    with lora.enabled(model, True):
        first_scores = runtime.logits(model, context["first"])
        first = state_loss(first_scores, orders[0], row["state"], state_ids)
        teacher = first[3].detach()
        (0.5 * backward_scale * first[0]).backward()
        first_values = {
            "classification": float(first[1].detach()),
            "margin_loss": float(first[2].detach()),
            "margin": float(first[4].detach()),
        }
        del first_scores, first

        second_prepared = runtime.add_prompt(
            model, processor, context, train_prompt(row, orders[1]), device
        )
        second_scores = runtime.logits(model, second_prepared)
        second = state_loss(second_scores, orders[1], row["state"], state_ids)
        consistency = stop_gradient_symmetric_kl(teacher, second[3])
        second_total = 0.5 * second[0] + CONSISTENCY_WEIGHT * consistency
        (backward_scale * second_total).backward()
        values = {
            "loss": float(
                (
                    0.5
                    * (first_values["classification"] + MARGIN_WEIGHT * first_values["margin_loss"])
                    + second_total.detach()
                ).cpu()
            ),
            "classification": 0.5 * (first_values["classification"] + float(second[1].detach())),
            "symmetric_kl": float(consistency.detach()),
            "margin_loss": 0.5 * (first_values["margin_loss"] + float(second[2].detach())),
            "aligned_margins": [first_values["margin"], float(second[4].detach())],
            "tokens": [context["first"]["tokens"], second_prepared["tokens"]],
            "state": row["state"],
        }
    return values


def warmup_example(model, processor, ids, row, spec, device, scale):
    model.eval()
    with lora.enabled(model, False), torch.no_grad():
        context = runtime.context(model, processor, row, spec, original_prompt(row), device)
        prior = runtime.logits(model, context["first"])[ids[: len(row["choices"])]]
    gold = row["answer_index"]
    require(0 <= gold < len(prior), "Invalid source QA label")
    negative = next(
        i for i in torch.argsort(prior, descending=True, stable=True).tolist() if i != gold
    )
    order = [(gold, negative)[i] for i in pair_order(row["uid"])]
    inputs = runtime.add_prompt(model, processor, context, warmup_prompt(row, order), device)
    model.model.language_model.train()
    with lora.enabled(model, True):
        scores = runtime.logits(model, inputs)
    target = order.index(gold)
    conditional = F.cross_entropy(
        scores[ids[:2]].unsqueeze(0), torch.tensor([target], device=device)
    )
    full = F.cross_entropy(scores.unsqueeze(0), ids[target].view(1))
    loss = conditional + TOKEN_WEIGHT * full
    (loss * scale).backward()
    return float(loss.detach()), {"native_logits": prior.tolist()}


def train(args):
    warmup = args.phase == "warmup"
    seed, lr = (260910, 1e-5) if warmup else (261008, 5e-6)
    device = torch.device(args.device)
    rows = warmup_rows(read(args.rows)) if warmup else list(load_rows(args.rows))
    require(len(rows) == (2048 if warmup else 6144), "Incorrect number of training examples")
    require(len({r["uid"] for r in rows}) == len(rows), "Duplicate training UID")
    require(
        not any(
            "task" in r or r["uid"].lower().startswith(("vidhal:", "mhbench:", "videohallucer:"))
            for r in rows
        ),
        "Benchmark inputs are not training data",
    )
    media = read(args.media)
    require(all(row["video"] in media for row in rows), "Missing source media metadata")
    output = args.out / ("warmup.pt" if warmup else "verifier.pt")
    require(
        not output.exists() and (not warmup or not (args.out / "native.json").exists()),
        "Use a fresh output directory",
    )
    args.out.mkdir(exist_ok=True, parents=True)
    model, processor, state_ids, choice_ids = runtime.load_backbone(
        args.model, device, seed, args.init
    )
    model.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    manifests = {}
    for start in range(0, len(rows), ACCUMULATE):
        optimizer.zero_grad(set_to_none=True)
        batch = order[start : start + ACCUMULATE]
        losses = []
        for i in batch:
            row = rows[i]
            spec = media[row["video"]]
            if warmup:
                loss, manifests[row["uid"]] = warmup_example(
                    model, processor, choice_ids, row, spec, device, 1.0 / len(batch)
                )
            else:
                result = train_example(
                    model, processor, state_ids, row, spec, device, 1.0 / len(batch)
                )
                loss = result["loss"]
            losses.append(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        update = start // ACCUMULATE + 1
        print(f"Update {update}/{len(rows) // ACCUMULATE}  loss={np.mean(losses):.6f}", flush=True)
    with output.open("xb") as stream:
        torch.save(
            dict(
                weights=lora.state(model),
                update=update,
                training_examples=len(rows),
                order_digest=digest(order),
            ),
            stream,
        )
    if warmup:
        write_json(args.out / "native.json", manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("warmup", "verifier"))
    for flag in ("model", "rows", "media", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--init", type=Path, help="Required warm-start checkpoint for verifier")
    args = parser.parse_args()
    if (args.phase == "verifier") != bool(args.init):
        parser.error("Use --init only and always for the verifier phase")
    train(args)


if __name__ == "__main__":
    main()
