"""Adam (Kingma & Ba) over a dict of numpy parameters, matching torch.optim.Adam defaults
(betas 0.9/0.999, eps 1e-8, dense moments, no weight decay unless given)."""
from __future__ import annotations

import numpy as np


class Adam:
    def __init__(self, params: dict, lr: float, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.p, self.lr, (self.b1, self.b2), self.eps, self.wd = params, lr, betas, eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, g in grads.items():
            if self.wd:
                g = g + self.wd * self.p[k]
            self.m[k] *= self.b1; self.m[k] += (1 - self.b1) * g
            self.v[k] *= self.b2; self.v[k] += (1 - self.b2) * g * g
            self.p[k] -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
