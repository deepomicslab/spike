"""Downstream edge ranking. No fitting or forward-prediction code depends on this module."""
from __future__ import annotations

import numpy as np


def normalize_salience(raw, receivers):
    """Normalize aligned, seed-averaged non-self scores on one tissue graph."""
    raw = np.asarray(raw, dtype=np.float64)
    receivers = np.asarray(receivers)
    if raw.ndim != 1 or receivers.shape != raw.shape:
        raise ValueError("Expected one receiver per non-self score")
    if not raw.size:
        return np.empty(0, dtype=np.float32)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Scores must be finite and nonnegative")
    z = np.log1p(raw)
    z = (z - z.mean()) / max(float(z.std(ddof=0)), 1e-6)
    numer = np.exp(np.clip(z, -8., 8.))
    _, codes = np.unique(receivers, return_inverse=True)
    denom = 4.0 + np.bincount(codes, weights=numer)
    return (numer / denom[codes]).astype(np.float32)


def ensemble_salience(models_and_states, edges):
    """Average raw sensitivities across fits on a single ordered graph before normalization."""
    fits = list(models_and_states)
    if not fits:
        raise ValueError("Supply at least one fitted model and its matching hidden state")
    flags = {model.include_lr_branch for model, _ in fits}
    if len(flags) != 1:
        raise ValueError("Cannot pool spatial and non-spatial fits")
    if flags == {False} or not edges:
        return np.zeros(len(edges), dtype=np.float32)
    raw = np.stack([model.raw_edge_salience(h, edges) for model, h in fits])
    return normalize_salience(raw.mean(axis=0), [edge[1] for edge in edges])
