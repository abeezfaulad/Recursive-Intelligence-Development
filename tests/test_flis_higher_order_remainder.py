"""Numerical checks for the higher-order FLIS derivative remainder theorem.

These checks exercise polynomial examples with known derivative bounds. They
do not certify derivative bounds for arbitrary RID neural networks.
"""
import itertools
import math

import numpy as np


def _corner_dividend(order, coefficients):
    """For f(x)=c0*prod(x_i) + sum c_i*x_i^2*prod_{j!=i}(x_j)."""
    total = 0.0
    for mask in range(1 << order):
        x = np.array([(mask >> i) & 1 for i in range(order)], dtype=float)
        value = coefficients[0] * float(np.prod(x))
        for i in range(order):
            other = float(np.prod(np.delete(x, i))) if order > 1 else 1.0
            value += coefficients[i + 1] * x[i] ** 2 * other
        parity = (-1) ** (order - int(mask.bit_count()))
        total += parity * value
    return total


def test_higher_order_unit_cube_remainder_bound_orders_two_to_five():
    rng = np.random.default_rng(20261209)
    for order in range(2, 6):
        for _ in range(100):
            coeff = rng.normal(size=order + 1)
            # D_T f(0) = c0; each |partial_k D_T f| <= 2|c_k|
            exact = _corner_dividend(order, coeff)
            leading = float(coeff[0])
            bound = sum(abs(float(c)) for c in coeff[1:])
            assert abs(exact - leading) <= bound + 1e-12


def test_rectangular_remainder_bound_for_positive_and_negative_activations():
    rng = np.random.default_rng(17)
    for order in range(2, 5):
        for _ in range(100):
            coeff = rng.normal(size=order + 1)
            a = rng.uniform(-0.8, 0.8, size=order)
            total = 0.0
            for mask in range(1 << order):
                x = np.array([a[i] if (mask >> i) & 1 else 0.0 for i in range(order)])
                value = coeff[0] * float(np.prod(x))
                for i in range(order):
                    other = float(np.prod(np.delete(x, i))) if order > 1 else 1.0
                    value += coeff[i + 1] * x[i] ** 2 * other
                total += (-1) ** (order - mask.bit_count()) * value
            leading = float(np.prod(a) * coeff[0])
            bound = 0.5 * abs(float(np.prod(a))) * sum(
                abs(float(a[i])) * 2.0 * abs(float(coeff[i + 1]))
                for i in range(order)
            )
            assert abs(total - leading) <= bound + 1e-12


def test_pairwise_hessian_bound_matches_closed_form():
    # f(x,y) = c0*x*y + cx*x^2*y + cy*x*y^2
    c0, cx, cy = 0.7, -0.3, 0.2
    exact = c0 + cx + cy
    hessian_ij_at_zero = c0
    bound = abs(cx) + abs(cy)
    assert abs(exact - hessian_ij_at_zero) <= bound
