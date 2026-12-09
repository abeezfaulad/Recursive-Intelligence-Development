import math

import pytest

from rid.theory.few_shot_transfer import (
    few_shot_transfer_bound,
    few_shot_transfer_bound_from_initialization_lipschitz,
)


def test_bound_matches_the_k_step_perturbation_recurrence():
    d = 0.2
    delta = 0.03
    alpha = 0.1
    beta = 0.7
    kappa = 1.4
    for _ in range(5):
        d = (1.0 + alpha * beta) * d + alpha * kappa * delta
    result = few_shot_transfer_bound(
        initial_parameter_distance=0.2,
        representation_distance=0.03,
        step_size=0.1,
        support_gradient_smoothness=0.7,
        gradient_representation_sensitivity=1.4,
        query_loss_parameter_lipschitz=2.0,
        query_loss_representation_lipschitz=0.5,
        steps=5,
    )
    assert result.parameter_distance == pytest.approx(d)
    assert result.query_risk_difference == pytest.approx(2.0 * d + 0.5 * delta)
    assert result.steps == 5


def test_zero_smoothness_has_the_linear_perturbation_limit():
    result = few_shot_transfer_bound(
        initial_parameter_distance=0.4,
        representation_distance=0.2,
        step_size=0.05,
        support_gradient_smoothness=0.0,
        gradient_representation_sensitivity=3.0,
        query_loss_parameter_lipschitz=1.0,
        query_loss_representation_lipschitz=2.0,
        steps=4,
    )
    assert result.parameter_distance == pytest.approx(0.4 + 4 * 0.05 * 3.0 * 0.2)
    assert result.query_risk_difference == pytest.approx(
        result.parameter_distance + 2.0 * 0.2
    )


def test_zero_steps_returns_initial_parameter_gap_plus_query_input_gap():
    result = few_shot_transfer_bound(
        initial_parameter_distance=0.3,
        representation_distance=0.1,
        step_size=0.2,
        support_gradient_smoothness=1.0,
        gradient_representation_sensitivity=2.0,
        query_loss_parameter_lipschitz=4.0,
        query_loss_representation_lipschitz=3.0,
        steps=0,
    )
    assert result.parameter_distance == pytest.approx(0.3)
    assert result.query_risk_difference == pytest.approx(4 * 0.3 + 3 * 0.1)


def test_identical_representations_and_initial_parameters_have_zero_bound():
    result = few_shot_transfer_bound(
        initial_parameter_distance=0.0,
        representation_distance=0.0,
        step_size=0.1,
        support_gradient_smoothness=10.0,
        gradient_representation_sensitivity=10.0,
        query_loss_parameter_lipschitz=10.0,
        query_loss_representation_lipschitz=10.0,
        steps=100,
    )
    assert result.parameter_distance == 0.0
    assert result.query_risk_difference == 0.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("initial_parameter_distance", -1.0),
        ("representation_distance", math.inf),
        ("step_size", float("nan")),
        ("support_gradient_smoothness", -0.1),
        ("gradient_representation_sensitivity", -0.1),
        ("query_loss_parameter_lipschitz", -1.0),
        ("query_loss_representation_lipschitz", -1.0),
    ],
)
def test_bound_rejects_invalid_constants(field, value):
    values = {
        "initial_parameter_distance": 0.1,
        "representation_distance": 0.1,
        "step_size": 0.1,
        "support_gradient_smoothness": 0.1,
        "gradient_representation_sensitivity": 0.1,
        "query_loss_parameter_lipschitz": 1.0,
        "query_loss_representation_lipschitz": 1.0,
        "steps": 2,
    }
    values[field] = value
    with pytest.raises(ValueError):
        few_shot_transfer_bound(**values)


def test_bound_rejects_non_integer_step_count():
    values = {
        "initial_parameter_distance": 0.1,
        "representation_distance": 0.1,
        "step_size": 0.1,
        "support_gradient_smoothness": 0.1,
        "gradient_representation_sensitivity": 0.1,
        "query_loss_parameter_lipschitz": 1.0,
        "query_loss_representation_lipschitz": 1.0,
        "steps": 1.5,
    }
    with pytest.raises(ValueError, match="steps"):
        few_shot_transfer_bound(**values)



def test_graph_distance_corollary_substitutes_lipschitz_initialization_bound():
    args = {
        "representation_distance": 0.03,
        "step_size": 0.1,
        "support_gradient_smoothness": 0.7,
        "gradient_representation_sensitivity": 1.4,
        "query_loss_parameter_lipschitz": 2.0,
        "query_loss_representation_lipschitz": 0.5,
        "steps": 5,
    }
    corollary = few_shot_transfer_bound_from_initialization_lipschitz(
        initialization_parameter_lipschitz=4.0,
        **args,
    )
    direct = few_shot_transfer_bound(
        initial_parameter_distance=4.0 * args["representation_distance"],
        **args,
    )
    assert corollary == direct


def test_graph_distance_corollary_rejects_invalid_initialization_constant():
    with pytest.raises(ValueError, match="initialization_parameter_lipschitz"):
        few_shot_transfer_bound_from_initialization_lipschitz(
            initialization_parameter_lipschitz=-1.0,
            representation_distance=0.1,
            step_size=0.1,
            support_gradient_smoothness=0.1,
            gradient_representation_sensitivity=0.1,
            query_loss_parameter_lipschitz=1.0,
            query_loss_representation_lipschitz=1.0,
            steps=1,
        )
