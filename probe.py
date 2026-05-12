"""
probe.py — Hallucination probe classifier (student-implemented).

Implements ``HallucinationProbe``, a binary MLP that classifies feature
vectors as truthful (0) or hallucinated (1).  Called from ``solution.py``
via ``evaluate.run_evaluation``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


class HallucinationProbe(nn.Module):
    """Binary classifier with dropout and batch normalization for robustness."""

    def __init__(self, hidden_dims: list[int] = [512, 256], dropout_rate: float = 0.3) -> None:
        super().__init__()
        self._net: nn.Sequential | None = None
        self._scaler = StandardScaler()
        self._threshold: float = 0.5
        self._hidden_dims = hidden_dims
        self._dropout_rate = dropout_rate

    def _build_network(self, input_dim: int) -> None:
        """Build MLP with batch norm and dropout for better generalization."""
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in self._hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(self._dropout_rate),
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self._net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass — returns raw logits of shape ``(n_samples,)``."""
        if self._net is None:
            raise RuntimeError("Call fit() before forward().")
        return self._net(x).squeeze(-1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        """Train with early stopping and learning rate scheduling."""
        X_scaled = self._scaler.fit_transform(X)
        self._build_network(X_scaled.shape[1])

        # Convert to tensors
        X_t = torch.from_numpy(X_scaled).float()
        y_t = torch.from_numpy(y.astype(np.float32))

        # Handle class imbalance
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # Split for validation (20% of training data)
        n_val = int(0.2 * len(X))
        indices = torch.randperm(len(X))
        train_idx = indices[n_val:]
        val_idx = indices[:n_val]
        
        X_train, X_val = X_t[train_idx], X_t[val_idx]
        y_train, y_val = y_t[train_idx], y_t[val_idx]

        # Optimizer with weight decay
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=False
        )

        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        self.train()
        for epoch in range(150):  # Max epochs
            # Training
            optimizer.zero_grad()
            logits = self(X_train)
            loss = criterion(logits, y_train)
            loss.backward()
            optimizer.step()
            
            # Validation
            self.eval()
            with torch.no_grad():
                val_logits = self(X_val)
                val_loss = criterion(val_logits, y_val)
            self.train()
            
            scheduler.step(val_loss)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= 15:
                    break
        
        # Restore best model
        if best_state is not None:
            self.load_state_dict(best_state)
        
        self.eval()
        return self

    def fit_hyperparameters(
        self, X_val: np.ndarray, y_val: np.ndarray
    ) -> "HallucinationProbe":
        """Tune decision threshold to maximize F1 on validation set."""
        probs = self.predict_proba(X_val)[:, 1]
        
        # Grid search over thresholds
        candidates = np.linspace(0.1, 0.9, 81)  # Fine grid
        best_threshold = 0.5
        best_f1 = -1.0
        
        for t in candidates:
            y_pred_t = (probs >= t).astype(int)
            score = f1_score(y_val, y_pred_t, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(t)
        
        # Also check the default 0.5
        y_pred_default = (probs >= 0.5).astype(int)
        default_f1 = f1_score(y_val, y_pred_default, zero_division=0)
        if default_f1 > best_f1:
            best_threshold = 0.5
            best_f1 = default_f1
        
        self._threshold = best_threshold
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels using tuned threshold."""
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates."""
        X_scaled = self._scaler.transform(X)
        X_t = torch.from_numpy(X_scaled).float()
        
        with torch.no_grad():
            logits = self(X_t)
            prob_pos = torch.sigmoid(logits).numpy()
        
        return np.stack([1.0 - prob_pos, prob_pos], axis=1)