"""Symptom-dropout augmentation: simulates users who report only some symptoms."""
import numpy as np


def drop_symptoms(x, keep_frac, rng):
    """Keep each present symptom with probability keep_frac (at least one stays)."""
    x = x.copy()
    idx = np.flatnonzero(x)
    if len(idx) == 0:
        return x
    mask = rng.random(len(idx)) < keep_frac
    if not mask.any():
        mask[rng.integers(len(idx))] = True
    x[idx[~mask]] = 0
    return x


def augment(X, y, copies=5, low=0.4, high=1.0, seed=0):
    """Return X,y plus `copies` dropout versions of every row (TRAIN data only)."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(np.array([drop_symptoms(r, rng.uniform(low, high), rng) for r in X]))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)
