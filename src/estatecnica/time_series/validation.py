"""Chronological validation folds with an optional gap."""

import numpy as np


def rolling_origin_folds(y, initial_train_size, horizon, step=1, gap=0,
                         expanding=True):
    """Return train/validation indices, excluding ``gap`` rows before each fold.

    Fold lengths are in observations, not elapsed time. Callers should use
    regular timestamps when they need comparable calendar-duration folds.
    """
    if not all(isinstance(value, int) and not isinstance(value, bool)
               for value in (initial_train_size, horizon, step, gap)):
        raise ValueError("fold sizes and gap must be integers")
    if initial_train_size < 1 or horizon < 1 or step < 1 or gap < 0:
        raise ValueError("train size, horizon, and step must be positive; gap nonnegative")
    if not isinstance(expanding, bool):
        raise ValueError("expanding must be Boolean")
    n = len(y)
    if initial_train_size + gap + horizon > n:
        raise ValueError("not enough observations for one complete fold")
    folds = []
    for train_end in range(initial_train_size, n - gap - horizon + 1, step):
        train_start = 0 if expanding else train_end - initial_train_size
        folds.append((np.arange(train_start, train_end),
                      np.arange(train_end + gap, train_end + gap + horizon)))
    return folds
