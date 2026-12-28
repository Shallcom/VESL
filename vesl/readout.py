"""Source-trained utility readout used only to establish the reference answer."""

import numpy as np

from .decision import RECOVERY_THRESHOLD
from .prompts import pair_order
from .utils import require


class Readout:
    def __init__(self, value):
        self.coef = np.asarray(value["coef"], dtype=np.float64)
        self.intercept = np.asarray(value["intercept"], dtype=np.float64)
        require(
            self.coef.shape == (3, 4096)
            and self.intercept.shape == (3,)
            and value["recover"] == {"enabled": True, "threshold": RECOVERY_THRESHOLD}
            and not value["revert"]["enabled"],
            "Unexpected readout policy",
        )

    def probabilities(self, hidden, uid):
        values = np.asarray(hidden, dtype=np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        require(
            values.shape == (2, 4096) and np.isfinite(values).all() and (norms > 0).all(),
            "Invalid target hidden state",
        )
        values = values / norms
        logits = values @ self.coef.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        displayed = np.exp(logits)
        displayed /= displayed.sum(axis=1, keepdims=True)
        canonical = np.zeros_like(displayed)
        for reverse in (False, True):
            order = pair_order(uid, reverse)
            canonical[int(reverse)] = displayed[int(reverse)][[order.index(0), order.index(1), 2]]
        return canonical
