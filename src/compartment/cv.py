"""Grouped-by-target K-fold, repeated with seeds.  A target is never split across folds."""
from __future__ import annotations

import numpy as np

SEEDS = (42, 123, 2024)
K = 5  # 80/20 by target, like the official split (UNVERIFIED that the official split is exactly 80/20)


def group_folds(groups, k: int = K, seed: int = 42) -> np.ndarray:
    """Return fold id per row.  Unique groups are shuffled with `seed` and dealt round-robin,
    so fold sizes (in targets) differ by at most 1."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uniq))
    fold_of = {g: i % k for i, g in zip(range(len(uniq)), uniq[perm])}
    return np.array([fold_of[g] for g in groups])


def splits(groups, k: int = K, seed: int = 42):
    f = group_folds(groups, k, seed)
    for i in range(k):
        yield i, np.where(f != i)[0], np.where(f == i)[0]


def check_no_leak(groups, k: int = K, seed: int = 42) -> None:
    groups = np.asarray(groups)
    for i, tr, te in splits(groups, k, seed):
        both = set(groups[tr]) & set(groups[te])
        assert not both, f"fold {i}: targets in both train and test: {sorted(both)[:3]}"
