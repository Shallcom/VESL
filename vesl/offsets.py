"""Head-aligned activation capture, source statistics and scoped injection."""

from contextlib import contextmanager
import math

import numpy as np
import torch


def sites(model):
    config = model.config.text_config
    layers = model.model.language_model.layers
    expected = [i for i, kind in enumerate(config.layer_types) if kind == "full_attention"]
    if len(layers) != config.num_hidden_layers or not expected:
        raise ValueError("Unsupported decoder structure")
    result = {}
    width = config.num_attention_heads * config.head_dim
    for i in expected:
        module = layers[i].self_attn.o_proj
        base = getattr(module, "base", module)
        if (
            not isinstance(base, torch.nn.Linear)
            or base.in_features != width
            or base.out_features != config.hidden_size
        ):
            raise ValueError("Projection geometry does not match head layout")
        result[i] = module
    return result, config.num_attention_heads, config.head_dim


@contextmanager
def capture(model):
    modules, heads, dim = sites(model)
    values, handles = {}, []

    def hook(index):
        def save(module, args):
            if index in values or len(args) != 1:
                raise ValueError("Unexpected repeated projection call")
            x = args[0]
            if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != heads * dim:
                raise ValueError("Invalid projection input")
            values[index] = x[0, -1].detach().float().cpu().reshape(heads, dim).numpy().copy()

        return save

    try:
        for index, module in modules.items():
            handles.append(module.register_forward_pre_hook(hook(index)))
        yield values
        if set(values) != set(modules):
            raise ValueError("Not every full-attention module was captured")
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def inject(model, entries, alpha):
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid intervention strength")
    modules, heads, dim = sites(model)
    if not entries:
        raise ValueError("No intervention heads selected")
    grouped = {}
    for value in entries:
        layer, head = value["layer"], value["head"]
        direction = np.asarray(value["direction"], dtype=np.float32)
        scale = float(value["scale"])
        if (
            type(layer) is not int
            or type(head) is not int
            or layer not in modules
            or not 0 <= head < heads
            or direction.shape != (dim,)
            or not np.isfinite(direction).all()
            or not math.isfinite(scale)
            or scale < 0
            or not np.isclose(np.linalg.norm(direction), 1, atol=1e-5)
        ):
            raise ValueError("Invalid bank head or direction")
        if head in grouped.setdefault(layer, {}):
            raise ValueError("Duplicate intervention head")
        grouped[layer][head] = (direction, scale)
    calls = {layer: 0 for layer in grouped}
    receipt = {
        "alpha": alpha,
        "selected_heads": len(entries),
        "calls": calls,
        "changed_heads": 0,
        "delta_norm": 0.0,
    }
    handles = []

    def hook(layer):
        def apply(module, args):
            if len(args) != 1:
                raise ValueError("Invalid intervention projection arguments")
            x = args[0]
            if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != heads * dim:
                raise ValueError("Invalid intervention projection input")
            calls[layer] += 1
            if calls[layer] != 1:
                raise ValueError("This adapter only supports one uncached forward")
            if alpha == 0:
                return None
            out = x.clone()
            last = out[:, -1].reshape(1, heads, dim)
            for head, (direction, scale) in grouped[layer].items():
                last[:, head] += torch.as_tensor(direction, device=x.device, dtype=x.dtype) * (
                    alpha * scale
                )
            difference = (out[:, -1] - x[:, -1]).float().reshape(heads, dim)
            receipt["changed_heads"] += int((difference.norm(dim=-1) > 0).sum())
            receipt["delta_norm"] += float(difference.norm())
            return (out,)

        return apply

    try:
        for layer in grouped:
            handles.append(modules[layer].register_forward_pre_hook(hook(layer)))
        yield receipt
        if not all(count == 1 for count in calls.values()):
            raise ValueError("Selected intervention modules did not execute")
    finally:
        for handle in handles:
            handle.remove()


def centroid_separability(normal, reduced):
    """Keep the two views of every source video in the same fold."""
    if normal.shape != reduced.shape or normal.ndim != 4 or len(normal) < 4:
        raise ValueError("Need paired [video, layer, head, dim] activations")
    if not np.isfinite(normal).all() or not np.isfinite(reduced).all():
        raise ValueError("Nonfinite source activations")
    correct = np.zeros(normal.shape[1:3], dtype=np.float64)
    total = 0
    for fold in (0, 1):
        test = np.arange(len(normal)) % 2 == fold
        train = ~test
        center_n, center_r = normal[train].mean(0), reduced[train].mean(0)
        for x, own, other in (
            (normal[test], center_n, center_r),
            (reduced[test], center_r, center_n),
        ):
            correct += (((x - own) ** 2).sum(-1) < ((x - other) ** 2).sum(-1)).sum(0)
            total += len(x)
    return correct / total


def build_entries(normal, reduced, layer_ids, top_heads):
    normal, reduced = np.asarray(normal, dtype=np.float64), np.asarray(reduced, dtype=np.float64)
    ranks = centroid_separability(normal, reduced)
    if len(layer_ids) != normal.shape[1] or len(set(layer_ids)) != len(layer_ids):
        raise ValueError("Layer identity mismatch")
    directions = (normal - reduced).mean(0)
    norms = np.linalg.norm(directions, axis=-1)
    pooled = np.concatenate((normal, reduced), axis=0)
    candidates = []
    for li, layer in enumerate(layer_ids):
        for head in range(normal.shape[2]):
            if norms[li, head] <= 1e-10:
                continue
            direction = directions[li, head] / norms[li, head]
            scale = float(np.std(pooled[:, li, head] @ direction, ddof=0))
            if not np.isfinite(scale) or scale <= 0:
                continue
            candidates.append(
                {
                    "layer": layer,
                    "head": head,
                    "direction": direction.tolist(),
                    "scale": scale,
                    "source_separability": float(ranks[li, head]),
                }
            )
    if type(top_heads) is not int or not 0 < top_heads <= len(candidates):
        raise ValueError("Insufficient nonzero source directions")
    return sorted(candidates, key=lambda e: (-e["source_separability"], e["layer"], e["head"]))[
        :top_heads
    ]


def temporal_profile(raw, grid, merge=2):
    values = (
        raw.detach().float().cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
    )
    t, h, w = [int(v) for v in grid]
    if t < 2 or h % merge or w % merge or values.ndim != 2:
        raise ValueError("Unsupported visual grid")
    if len(values) != t * (h // merge) * (w // merge) or not np.isfinite(values).all():
        raise ValueError("Visual profile/grid mismatch")
    means = values.reshape(t, -1, values.shape[-1]).mean(1)
    norms = np.linalg.norm(means, axis=-1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Zero temporal embedding")
    means /= norms
    adjacent = np.clip(1 - (means[1:] * means[:-1]).sum(-1), 0, 2)
    return np.asarray(
        [
            adjacent.mean(),
            np.quantile(adjacent, 0.9),
            adjacent.max(),
            np.clip(1 - means[0] @ means[-1], 0, 2),
        ],
        dtype=np.float64,
    )


def router(profiles, regimes):
    x = np.asarray(profiles, dtype=np.float64)
    y = np.asarray(regimes)
    if x.ndim != 2 or x.shape[1] != 4 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Invalid temporal source profiles")
    if set(y) != {"action", "temporal"}:
        raise ValueError("Need both source regimes")
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    z = (x - mean) / scale
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "centroids": {k: z[y == k].mean(0).tolist() for k in ("action", "temporal")},
    }


def route(profile, spec):
    x = np.asarray(profile, dtype=np.float64)
    mean, scale = np.asarray(spec["mean"]), np.asarray(spec["scale"])
    if (
        x.shape != (4,)
        or mean.shape != (4,)
        or scale.shape != (4,)
        or not all(np.isfinite(v).all() for v in (x, mean, scale))
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid router geometry")
    if set(spec["centroids"]) != {"action", "temporal"} or any(
        np.asarray(v).shape != (4,) or not np.isfinite(v).all() for v in spec["centroids"].values()
    ):
        raise ValueError("Invalid router centroid geometry")
    z = (x - mean) / scale
    distance = {k: float(np.square(z - np.asarray(v)).sum()) for k, v in spec["centroids"].items()}
    if set(distance) != {"action", "temporal"} or not all(
        math.isfinite(v) for v in distance.values()
    ):
        raise ValueError("Nonfinite router distance")
    return min(distance, key=lambda k: (distance[k], k)), distance
