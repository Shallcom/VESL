"""Verifier-only LoRA matching the Qwen3.5-9B attention layers."""

from contextlib import contextmanager
import math

import torch
from torch import nn

from .utils import require

RANK = 16
ALPHA = 32


class LoRA(nn.Module):
    enabled = True

    def __init__(self, base):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        self.a = nn.Linear(
            base.in_features, RANK, bias=False, dtype=torch.float32, device=base.weight.device
        )
        self.b = nn.Linear(
            RANK, base.out_features, bias=False, dtype=torch.float32, device=base.weight.device
        )
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, value):
        result = self.base(value)
        if not self.enabled:
            return result
        delta = self.b(self.a(value.float())) * (ALPHA / RANK)
        return result + delta.to(result.dtype)


def install(model):
    model.requires_grad_(False)
    count = 0
    for layer in model.model.language_model.layers:
        if not hasattr(layer, "self_attn"):
            continue
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base = getattr(layer.self_attn, name)
            require(isinstance(base, nn.Linear), "Unexpected attention projection")
            setattr(layer.self_attn, name, LoRA(base))
            count += 1
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    require(count == 32 and trainable == 3932160, "Verifier adapter scope changed")


@contextmanager
def enabled(model, value):
    modules = [module for module in model.modules() if isinstance(module, LoRA)]
    previous = [module.enabled for module in modules]
    for module in modules:
        module.enabled = value
    try:
        yield
    finally:
        for module, old in zip(modules, previous):
            module.enabled = old


def state(model):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load(model, weights):
    parameters = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    require(parameters.keys() == weights.keys(), "Verifier checkpoint keys changed")
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = weights[name]
            require(
                value.shape == parameter.shape and bool(torch.isfinite(value).all()),
                "Invalid verifier checkpoint tensor",
            )
            parameter.copy_(value)
