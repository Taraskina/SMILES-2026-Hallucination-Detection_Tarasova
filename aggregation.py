"""
aggregation.py — Token aggregation strategy and feature extraction
               (student-implemented).

Converts per-token, per-layer hidden states from the extraction loop in
``solution.py`` into flat feature vectors for the probe classifier.

Two stages can be customised independently:

  1. ``aggregate`` — select layers and token positions, pool into a vector.
  2. ``extract_geometric_features`` — optional hand-crafted features
     (enabled by setting ``USE_GEOMETRIC = True`` in ``solution.py``).

Both stages are combined by ``aggregation_and_feature_extraction``, the
single entry point called from the notebook.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert per-token hidden states into a single feature vector.
    
    Uses multiple strategies: mean pooling, std deviation, and token differences.
    
    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        Feature vector of shape ``(hidden_dim * 3,)`` combining:
        - mean pooled representation
        - standard deviation across tokens
        - difference between last and first token
    """
    n_layers, seq_len, hidden_dim = hidden_states.shape
    
    # Find real sequence length (non-padding)
    real_len = int(attention_mask.sum().item())
    
    # Use the final transformer layer (most semantically rich)
    final_layer = hidden_states[-1, :real_len, :]  # (real_len, hidden_dim)
    
    # Strategy 1: Mean pooling across all real tokens
    mean_pooled = final_layer.mean(dim=0)  # (hidden_dim,)
    
    # Strategy 2: Standard deviation across tokens (captures uncertainty)
    std_tokens = final_layer.std(dim=0)  # (hidden_dim,)
    
    # Strategy 3: Difference between last and first token (captures change)
    first_token = final_layer[0, :]  # (hidden_dim,)
    last_token = final_layer[-1, :]  # (hidden_dim,)
    first_last_diff = last_token - first_token  # (hidden_dim,)
    
    # Combine all features
    features = torch.cat([mean_pooled, std_tokens, first_last_diff])
    
    return features


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract hand-crafted geometric / statistical features from hidden states.
    
    Called only when ``USE_GEOMETRIC = True`` in ``solution.py``.
    
    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        Geometric features: [layer_norm, representation_drift, sequence_length]
    """
    n_layers, seq_len, hidden_dim = hidden_states.shape
    real_len = int(attention_mask.sum().item())
    
    features = []
    
    # Feature 1: Average layer norm across all layers (measures "activation")
    layer_norms = []
    for layer_idx in range(n_layers):
        layer_hidden = hidden_states[layer_idx, :real_len, :]
        layer_norms.append(layer_hidden.norm(dim=-1).mean().item())
    features.append(float(np.mean(layer_norms)))
    
    # Feature 2: Representation drift (cosine similarity between early and late layers)
    early_layer = hidden_states[n_layers // 3, :real_len, :].mean(dim=0)
    late_layer = hidden_states[-1, :real_len, :].mean(dim=0)
    cos_sim = F.cosine_similarity(early_layer.unsqueeze(0), late_layer.unsqueeze(0))
    features.append(cos_sim.item())
    
    # Feature 3: Sequence length normalized
    max_len = 512  # MAX_LENGTH from model.py
    features.append(real_len / max_len)
    
    # Feature 4: Response length (detect when model generates very short answers)
    # This requires knowing where the response starts - we approximate
    # by checking for EOS token or taking last part
    
    return torch.tensor(features, dtype=hidden_states.dtype)


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """Aggregate hidden states and optionally append geometric features.
    
    Main entry point called from ``solution.py`` for each sample.
    
    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``
        attention_mask: 1-D tensor of shape ``(seq_len,)``
        use_geometric:  Whether to append geometric features

    Returns:
        Feature vector of dimension:
        - Without geometric: hidden_dim * 3 (2688 for hidden_dim=896)
        - With geometric: hidden_dim * 3 + 4
    """
    agg_features = aggregate(hidden_states, attention_mask)
    
    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features])
    
    return agg_features


# Add numpy import for geometric features
import numpy as np