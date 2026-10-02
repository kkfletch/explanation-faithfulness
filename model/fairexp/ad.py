"""A small reverse-mode automatic differentiation engine over numpy arrays.

Enough for the graph baselines: dense and sparse (constant-matrix) products, row gathers,
elementwise maths with broadcasting, reductions. Every op is checked against finite
differences in tests/test_ad.py.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for ax, n in enumerate(shape):
        if n == 1 and g.shape[ax] != 1:
            g = g.sum(ax, keepdims=True)
    return g


class T:
    __slots__ = ("v", "g", "parents", "back", "req")

    def __init__(self, v, parents=(), back=None, req=False):
        self.v = np.asarray(v, dtype=np.float64) if not isinstance(v, np.ndarray) else v
        self.g, self.parents, self.back, self.req = None, parents, back, req or any(p.req for p in parents)

    # ---- graph
    def backward(self):
        # iterative post-order walk: a recursive closure would form a reference cycle that keeps
        # the whole graph (and its arrays) alive until the cyclic garbage collector runs
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            t, done = stack.pop()
            if done:
                order.append(t); continue
            if id(t) in seen or not t.req:
                continue
            seen.add(id(t))
            stack.append((t, True))
            stack.extend((p, False) for p in t.parents if p.req and id(p) not in seen)
        self.g = np.ones_like(self.v)
        for t in reversed(order):
            if t.back is not None and t.g is not None:
                for p, gp in zip(t.parents, t.back(t.g)):
                    if p.req and gp is not None:
                        p.g = gp if p.g is None else p.g + gp
            if t is not self and t.back is not None:
                t.g = None                                      # free intermediate gradients early

    # ---- arithmetic
    def __add__(self, o):
        o = _t(o)
        return T(self.v + o.v, (self, o), lambda g: (_unbroadcast(g, self.v.shape), _unbroadcast(g, o.v.shape)))

    __radd__ = __add__

    def __sub__(self, o):
        o = _t(o)
        return T(self.v - o.v, (self, o), lambda g: (_unbroadcast(g, self.v.shape), _unbroadcast(-g, o.v.shape)))

    def __rsub__(self, o):
        return _t(o) - self

    def __mul__(self, o):
        o = _t(o)
        return T(self.v * o.v, (self, o),
                 lambda g: (_unbroadcast(g * o.v, self.v.shape), _unbroadcast(g * self.v, o.v.shape)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _t(o)
        return T(self.v / o.v, (self, o),
                 lambda g: (_unbroadcast(g / o.v, self.v.shape), _unbroadcast(-g * self.v / o.v ** 2, o.v.shape)))

    def __neg__(self):
        return T(-self.v, (self,), lambda g: (-g,))

    def __pow__(self, k):
        return T(self.v ** k, (self,), lambda g: (g * k * self.v ** (k - 1),))

    def __matmul__(self, o):
        o = _t(o)
        return T(self.v @ o.v, (self, o), lambda g: (g @ o.v.T, self.v.T @ g))

    @property
    def T(self):
        return T(self.v.T, (self,), lambda g: (g.T,))

    def __getitem__(self, idx):
        """Row gather x[idx]; backward scatters with a sparse one-hot product (repeats summed)."""
        idx = np.asarray(idx)
        n = self.v.shape[0]

        def back(g):
            oh = sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(n, len(idx)))
            return (np.asarray(oh @ g.reshape(len(idx), -1)).reshape((n,) + g.shape[1:]),)
        return T(self.v[idx], (self,), back)

    # ---- reductions
    def sum(self, axis=None, keepdims=False):
        def back(g):
            if axis is None:
                return (np.broadcast_to(g, self.v.shape).copy(),)
            gg = g if keepdims else np.expand_dims(g, axis)
            return (np.broadcast_to(gg, self.v.shape).copy(),)
        return T(self.v.sum(axis=axis, keepdims=keepdims), (self,), back)

    def mean(self, axis=None, keepdims=False):
        n = self.v.size if axis is None else self.v.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / n)


def _t(x):
    return x if isinstance(x, T) else T(np.asarray(x, dtype=np.float64))


def param(v):
    return T(np.array(v, dtype=np.float64), req=True)


def const(v):
    return T(np.asarray(v, dtype=np.float64))


def exp(x):
    e = np.exp(x.v)
    return T(e, (x,), lambda g: (g * e,))


def log(x):
    return T(np.log(x.v), (x,), lambda g: (g / x.v,))


def sigmoid(x):
    s = 1 / (1 + np.exp(-x.v))
    return T(s, (x,), lambda g: (g * s * (1 - s),))


def logsigmoid(x):
    v = -np.logaddexp(0, -x.v)
    s = 1 / (1 + np.exp(-x.v))
    return T(v, (x,), lambda g: (g * (1 - s),))


def tanh(x):
    t = np.tanh(x.v)
    return T(t, (x,), lambda g: (g * (1 - t * t),))


def relu(x):
    return T(np.maximum(x.v, 0), (x,), lambda g: (g * (x.v > 0),))


def sqrt(x):
    r = np.sqrt(x.v)
    return T(r, (x,), lambda g: (g * 0.5 / r,))


def spmm(S, x):
    """Constant sparse matrix times T."""
    return T(np.asarray(S @ x.v), (x,), lambda g: (np.asarray(S.T @ g),))


def logsumexp(x, axis):
    m = x.v.max(axis=axis, keepdims=True)
    s = np.exp(x.v - m)
    lse = m + np.log(s.sum(axis=axis, keepdims=True))
    sm = s / s.sum(axis=axis, keepdims=True)
    return T(np.squeeze(lse, axis), (x,), lambda g: (np.expand_dims(g, axis) * sm,))


def normalize_rows(x, eps=1e-12):
    return x / sqrt((x * x).sum(axis=1, keepdims=True) + eps)


def cross_entropy(logits, labels):
    """Mean softmax cross-entropy for integer labels."""
    lse = logsumexp(logits, axis=1)
    picked = T(logits.v[np.arange(len(labels)), labels], (logits,),
               lambda g: (_scatter_pick(g, logits.v.shape, labels),))
    return (lse - picked).mean()


def _scatter_pick(g, shape, labels):
    out = np.zeros(shape)
    out[np.arange(len(labels)), labels] = g
    return out
