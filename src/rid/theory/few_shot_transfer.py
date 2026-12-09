"""Deterministic perturbation bound for few-shot gradient adaptation.

The function in this module evaluates a theorem-derived upper bound from
caller-supplied constants. It does not estimate or certify those constants.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FewShotTransferBound:
    """Upper bounds after a fixed number of coupled gradient steps."""

    parameter_distance: float
    query_risk_difference: float
    steps: int


def _nonnegative_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative real number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative real number") from exc
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative real number")
    return result


def few_shot_transfer_bound(
    *,
    initial_parameter_distance: float,
    representation_distance: float,
    step_size: float,
    support_gradient_smoothness: float,
    gradient_representation_sensitivity: float,
    query_loss_parameter_lipschitz: float,
    query_loss_representation_lipschitz: float,
    steps: int,
) -> FewShotTransferBound:
    """Evaluate the uniform K-step few-shot transfer stability bound.

    Two learners use the same support examples and K gradient-descent steps:
        theta[r,k+1] = theta[r,k] - alpha * grad F_r(theta[r,k]).

    The required assumptions are:
    - each support objective has beta-Lipschitz parameter gradients;
    - at a fixed parameter vector, the two support gradients differ by at
      most kappa times the distance between their representations;
    - the query loss is L_theta-Lipschitz in parameters and L_x-Lipschitz
      in the representation.

    The returned values are deterministic analytic bounds conditional on
    those assumptions. This function does not validate the assumptions.
    """
    names = {
        "initial_parameter_distance": initial_parameter_distance,
        "representation_distance": representation_distance,
        "step_size": step_size,
        "support_gradient_smoothness": support_gradient_smoothness,
        "gradient_representation_sensitivity": gradient_representation_sensitivity,
        "query_loss_parameter_lipschitz": query_loss_parameter_lipschitz,
        "query_loss_representation_lipschitz": query_loss_representation_lipschitz,
    }
    values = {name: _nonnegative_finite(value, name) for name, value in names.items()}
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a non-negative integer")

    distance = values["initial_parameter_distance"]
    representation_gap = values["representation_distance"]
    alpha = values["step_size"]
    beta = values["support_gradient_smoothness"]
    kappa = values["gradient_representation_sensitivity"]

    # Iterating the scalar recurrence avoids an unstable closed-form division
    # when beta is near zero and mirrors the induction in the proof.
    amplification = 1.0 + alpha * beta
    perturbation = alpha * kappa * representation_gap
    for _ in range(steps):
        distance = amplification * distance + perturbation
        if not math.isfinite(distance):
            raise OverflowError("few-shot parameter-distance bound overflowed")

    risk_bound = (
        values["query_loss_parameter_lipschitz"] * distance
        + values["query_loss_representation_lipschitz"] * representation_gap
    )
    if not math.isfinite(risk_bound):
        raise OverflowError("few-shot query-risk bound overflowed")
    return FewShotTransferBound(
        parameter_distance=distance,
        query_risk_difference=risk_bound,
        steps=steps,
    )



def few_shot_transfer_bound_from_initialization_lipschitz(
    *,
    initialization_parameter_lipschitz: float,
    representation_distance: float,
    step_size: float,
    support_gradient_smoothness: float,
    gradient_representation_sensitivity: float,
    query_loss_parameter_lipschitz: float,
    query_loss_representation_lipschitz: float,
    steps: int,
) -> FewShotTransferBound:
    """Evaluate the graph-distance corollary under a Lipschitz initialization map.

    This helper adds the explicit assumption
        ||theta_0^c - theta_0^d|| <= L_0 * representation_distance.
    It does not establish or certify that assumption. The caller must justify
    the initialization Lipschitz constant over the relevant graph domain.
    """
    l0 = _nonnegative_finite(
        initialization_parameter_lipschitz,
        "initialization_parameter_lipschitz",
    )
    delta_x = _nonnegative_finite(representation_distance, "representation_distance")
    initial_distance = l0 * delta_x
    if not math.isfinite(initial_distance):
        raise OverflowError("initialization parameter-distance bound overflowed")
    return few_shot_transfer_bound(
        initial_parameter_distance=initial_distance,
        representation_distance=delta_x,
        step_size=step_size,
        support_gradient_smoothness=support_gradient_smoothness,
        gradient_representation_sensitivity=gradient_representation_sensitivity,
        query_loss_parameter_lipschitz=query_loss_parameter_lipschitz,
        query_loss_representation_lipschitz=query_loss_representation_lipschitz,
        steps=steps,
    )
