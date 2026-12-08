"""Deterministic sensitivity bounds for the RID relationship feature map.

The bounds apply to the explicit pooled-state relationship map used by
GoodPCBAGNN. They do not bound the upstream GINE message-passing network.
"""
from __future__ import annotations

from math import isfinite, sqrt
from typing import Any

import numpy as np


def _finite_vector(values: Any, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def rid_layernorm_pooled_bound(gamma: Any, beta: Any) -> float:
    """Bound every pooled post-ReLU channel using the final LayerNorm params.

    For d channels, a centered vector normalized with LayerNorm's per-sample
    variance has each normalized coordinate bounded by sqrt(d-1). After the
    affine LayerNorm and ReLU, each node coordinate is therefore in [0, B],
    where B=max_i(|beta_i|+sqrt(d-1)|gamma_i|). Global mean pooling preserves
    this interval.
    """
    scale = _finite_vector(gamma, "gamma")
    shift = _finite_vector(beta, "beta")
    if scale.size < 2 or shift.size != scale.size:
        raise ValueError("gamma and beta must have the same length >= 2")
    return float(np.max(np.abs(shift) + sqrt(scale.size - 1) * np.abs(scale)))


def rid_relationship_feature_lipschitz_bound(
    pooled_bound: float,
    relationship_coefficients: Any,
    *,
    include_interactions: bool = True,
) -> dict[str, float | int | bool]:
    """Bound the RID pooled-state feature map's Euclidean Lipschitz constant.

    Each relationship feature is c_e*x_u*x_v for pooled coordinates in [0,B].
    The conservative Jacobian-Frobenius bound is L_r <= 2*B*||c||_2,
    including possible self-relationships. The pairwise-product interaction
    map has Jacobian-Frobenius bound sqrt(m-1)*||r||_2, yielding the composed
    bound L_p <= 2*sqrt(m-1)*B**3*||c||_2**2.
    """
    b = float(pooled_bound)
    coeffs = _finite_vector(relationship_coefficients, "relationship_coefficients")
    if not isfinite(b) or b < 0:
        raise ValueError("pooled_bound must be finite and non-negative")
    if not isinstance(include_interactions, bool):
        raise TypeError("include_interactions must be a bool")
    m = int(coeffs.size)
    coeff_norm = float(np.linalg.norm(coeffs))
    relationship_lipschitz = 2.0 * b * coeff_norm
    interaction_lipschitz = (
        2.0 * sqrt(m - 1) * (b ** 3) * (coeff_norm ** 2)
        if include_interactions and m > 1 else 0.0
    )
    feature_lipschitz = sqrt(
        1.0 + relationship_lipschitz ** 2 + interaction_lipschitz ** 2
    )
    return {
        "relationship_count": m,
        "interaction_count": m * (m - 1) // 2 if include_interactions else 0,
        "pooled_state_bound": b,
        "relationship_coefficient_l2": coeff_norm,
        "relationship_feature_lipschitz": relationship_lipschitz,
        "interaction_feature_lipschitz": interaction_lipschitz,
        "full_feature_map_lipschitz": feature_lipschitz,
        "includes_interactions": include_interactions,
    }



def goodpcba_gine_relationship_diagnostics(model: Any) -> dict[str, Any]:
    """Extract the exact post-pooling RID-map bounds from a GoodPCBAGNN model.

    The model must expose the attributes created by GoodPCBAGNN:
    norm2, rid_relationship_weights, rid_relationship_gates,
    include_relationship_interactions, and head. Tensor values are detached
    and copied to CPU NumPy arrays; model state is never modified.
    """
    required = (
        "norm2", "rid_relationship_weights", "rid_relationship_gates",
        "include_relationship_interactions", "head",
    )
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise TypeError(f"model is missing GoodPCBAGNN attributes: {', '.join(missing)}")

    def as_numpy(value: Any, name: str) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        array = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
        return array

    norm = model.norm2
    if getattr(norm, "weight", None) is None or getattr(norm, "bias", None) is None:
        raise ValueError("GoodPCBAGNN final LayerNorm must have affine weight and bias")
    gamma = as_numpy(norm.weight, "norm2.weight")
    beta = as_numpy(norm.bias, "norm2.bias")
    weights = _finite_vector(as_numpy(model.rid_relationship_weights, "relationship weights"),
                             "relationship weights")
    gates = _finite_vector(as_numpy(model.rid_relationship_gates, "relationship gates"),
                           "relationship gates")
    if weights.shape != gates.shape:
        raise ValueError("relationship weights and gates must have matching shapes")
    coefficients = weights * gates
    head_weight = as_numpy(model.head.weight, "head.weight")
    pooled_bound = rid_layernorm_pooled_bound(gamma, beta)
    feature = rid_relationship_feature_lipschitz_bound(
        pooled_bound,
        coefficients,
        include_interactions=model.include_relationship_interactions,
    )
    head_norm = float(np.linalg.norm(head_weight, ord=2))
    return {
        "pooled_state_bound": pooled_bound,
        "relationship_coefficients": tuple(float(value) for value in coefficients),
        "feature_map": feature,
        "head_spectral_norm": head_norm,
        "pooled_state_to_logit_lipschitz_bound": head_norm * float(
            feature["full_feature_map_lipschitz"]
        ),
        "scope": (
            "Bounds the GoodPCBAGNN post-pooling RID relationship map and shared "
            "linear head only; does not bound upstream GINE message passing."
        ),
    }


def rid_aligned_structure_perturbation_bound(
    pooled_bound: float,
    coefficients_a: Any,
    coefficients_b: Any,
    head_weight: Any,
    *,
    include_interactions: bool = True,
) -> dict[str, float | int]:
    """Bound same-pooled-state logit/loss change for aligned relationship slots.

    The two coefficient vectors must refer to exactly the same ordered
    (source,target) relationship slots. Their Euclidean distance is the
    structural metric used by this bound. The learned linear head is shared.
    The result does not cover changes to GINE message-passing edges/weights,
    relationship reordering, or changes in the base pooled embedding.
    """
    b = float(pooled_bound)
    ca = _finite_vector(coefficients_a, "coefficients_a")
    cb = _finite_vector(coefficients_b, "coefficients_b")
    weight = np.asarray(head_weight, dtype=float)
    if not isfinite(b) or b < 0:
        raise ValueError("pooled_bound must be finite and non-negative")
    if ca.shape != cb.shape:
        raise ValueError("coefficient vectors must have identical aligned shapes")
    if weight.ndim != 2 or not np.all(np.isfinite(weight)):
        raise ValueError("head_weight must be a finite 2D matrix")
    if not isinstance(include_interactions, bool):
        raise TypeError("include_interactions must be a bool")
    m = ca.size
    pair_count = m * (m - 1) // 2 if include_interactions else 0
    expected_features = weight.shape[1]
    base_feature_count = weight.shape[1] - m - pair_count
    if base_feature_count < 1:
        raise ValueError("head_weight width is incompatible with the relationship feature layout")

    delta = float(np.linalg.norm(ca - cb))
    max_coeff_norm = max(float(np.linalg.norm(ca)), float(np.linalg.norm(cb)))
    relationship_delta = (b ** 2) * delta
    interaction_delta = (
        sqrt(m - 1) * (b ** 4) * max_coeff_norm * delta
        if include_interactions and m > 1 else 0.0
    )
    feature_delta = sqrt(relationship_delta ** 2 + interaction_delta ** 2)
    head_operator_norm = float(np.linalg.norm(weight, ord=2))
    logit_delta = head_operator_norm * feature_delta
    return {
        "relationship_count": int(m),
        "aligned_structure_distance": delta,
        "pooled_state_bound": b,
        "relationship_feature_difference_bound": relationship_delta,
        "interaction_feature_difference_bound": interaction_delta,
        "feature_vector_difference_bound": feature_delta,
        "head_spectral_norm": head_operator_norm,
        "logit_difference_bound": logit_delta,
        "per_example_masked_bce_difference_bound": logit_delta,
        "head_input_width": int(expected_features),
        "base_feature_count": int(base_feature_count),
        "includes_interactions": include_interactions,
    }


__all__ = [
    "goodpcba_gine_relationship_diagnostics",\n    "rid_aligned_structure_perturbation_bound",
    "rid_layernorm_pooled_bound",
    "rid_relationship_feature_lipschitz_bound",
]
