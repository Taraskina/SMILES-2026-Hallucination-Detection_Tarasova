"""
splitting.py — Train / validation / test split utilities (student-implementable).

``split_data`` receives the label array ``y`` and, optionally, the full
DataFrame ``df`` (for group-aware splits).  It must return a list of
``(idx_train, idx_val, idx_test)`` tuples of integer index arrays.

Contract
--------
* ``idx_train``, ``idx_val``, ``idx_test`` are 1-D NumPy arrays of integer
  indices into the full dataset.
* ``idx_val`` may be ``None`` if no separate validation fold is needed.
* All indices must be non-overlapping; together they must cover every sample.
* Return a **list** — one element for a single split, K elements for k-fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    n_folds: int = 5,  # NEW: k-fold cross-validation
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    """Split dataset indices into train, validation, and test subsets.
    
    Uses k-fold cross-validation for more robust evaluation.
    
    Args:
        y:            Label array of shape ``(N,)`` with values in ``{0, 1}``.
        df:           Optional full DataFrame (same row order as ``y``).
        test_size:    Fraction of samples reserved for the held-out test set.
        val_size:     Fraction of samples reserved for validation.
        random_state: Random seed for reproducible splits.
        n_folds:      Number of folds for cross-validation.

    Returns:
        A list of ``(idx_train, idx_val, idx_test)`` tuples.
        For k-fold, returns n_folds splits where each fold uses a different
        validation set, and the test set is held out once.
    """
    np.random.seed(random_state)
    
    # First, hold out a fixed test set (stratified)
    idx = np.arange(len(y))
    idx_train_val, idx_test = train_test_split(
        idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    
    y_train_val = y[idx_train_val]
    
    # Create k-fold splits on the remaining data
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    splits = []
    
    for train_idx, val_idx in skf.split(idx_train_val, y_train_val):
        # Convert back to original indices
        train_orig = idx_train_val[train_idx]
        val_orig = idx_train_val[val_idx]
        splits.append((train_orig, val_orig, idx_test))
    
    return splits