"""Projection/pooling math: dot-with-unit-vector must commute with token mean
pooling, and masked-matmul pooling must equal an explicit loop."""

import numpy as np
import torch

from sycotrace.extract.hooks import pooled_dot


def test_dot_commutes_with_mean_pooling():
    rng = np.random.default_rng(0)
    h = torch.tensor(rng.normal(size=(7, 64)), dtype=torch.float64)  # [T, d]
    v = torch.tensor(rng.normal(size=64), dtype=torch.float64)
    v = v / v.norm()
    pooled_then_dot = pooled_dot(h.mean(dim=0, keepdim=True), v)[0]
    dot_then_pooled = (h @ v).mean()
    assert torch.allclose(pooled_then_dot, dot_then_pooled, atol=1e-12)


def test_masked_pool_matches_loop():
    rng = np.random.default_rng(1)
    B, T, d = 3, 11, 16
    h = torch.tensor(rng.normal(size=(B, T, d)), dtype=torch.float64)
    mask = torch.zeros(B, T, dtype=torch.float64)
    mask[0, 2] = 1  # single answer token
    mask[1, 3:9] = 1  # response span
    mask[2, :] = 1  # whole doc
    pooled = torch.einsum("bt,btd->bd", mask, h) / mask.sum(1, keepdim=True).clamp(min=1)
    for b in range(B):
        idx = mask[b].bool()
        assert torch.allclose(pooled[b], h[b, idx].mean(dim=0), atol=1e-12)


def test_centered_projection_not_cosine():
    """Score is (h - mu) . v_hat: shifting all activations by a constant along
    v changes raw scores identically but centered scores must be invariant."""
    rng = np.random.default_rng(2)
    acts = rng.normal(size=(100, 32))
    v = rng.normal(size=32)
    v /= np.linalg.norm(v)
    mu = acts.mean(axis=0)
    s0 = (acts - mu) @ v
    shifted = acts + 5.0 * v
    s1 = (shifted - shifted.mean(axis=0)) @ v
    assert np.allclose(s0, s1, atol=1e-10)
