#!/usr/bin/env python3
"""Planning-only power calculator for paired independent-cluster differences."""
from __future__ import annotations
import argparse
import json
import math


def _ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1")
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398,
         2.445134137142996, 3.754408661907416)
    lo, hi = 0.02425, 0.97575
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1-p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q*q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def _validate(effect, margin, sd, alpha, power):
    if not all(math.isfinite(x) for x in (effect, margin, sd)):
        raise ValueError("effect, margin, and sd must be finite")
    if effect <= margin or sd <= 0:
        raise ValueError("effect must exceed margin and sd must be > 0")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be strictly between 0 and 1")


def required_clusters(effect: float, margin: float, sd: float,
                      alpha: float = 0.025, target_power: float = 0.80) -> int:
    """Normal-approximation n for H0: mean <= margin vs mean = effect."""
    _validate(effect, margin, sd, alpha, target_power)
    return max(2, math.ceil(((_ppf(1-alpha)+_ppf(target_power))*sd/(effect-margin))**2))


def approximate_power(n: int, effect: float, margin: float, sd: float,
                      alpha: float = 0.025) -> float:
    if isinstance(n, bool) or n < 2:
        raise ValueError("n must be an integer >= 2")
    if not all(math.isfinite(x) for x in (effect, margin, sd)) or sd <= 0:
        raise ValueError("effect and margin must be finite; sd must be finite and > 0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    z = (effect-margin)*math.sqrt(n)/sd - _ppf(1-alpha)
    return 0.5*(1+math.erf(z/math.sqrt(2)))


def hoeffding_radius(n: int, alpha: float = 0.025,
                     lower: float = -1.0, upper: float = 1.0) -> float:
    if isinstance(n, bool) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if not 0 < alpha < 1 or not math.isfinite(lower+upper) or lower >= upper:
        raise ValueError("require 0 < alpha < 1 and finite lower < upper")
    return (upper-lower)*math.sqrt(math.log(1/alpha)/(2*n))


def hoeffding_required_clusters(radius: float, alpha: float = 0.025,
                                lower: float = -1.0, upper: float = 1.0) -> int:
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and > 0")
    if not 0 < alpha < 1 or not math.isfinite(lower+upper) or lower >= upper:
        raise ValueError("require 0 < alpha < 1 and finite lower < upper")
    return max(1, math.ceil((upper-lower)**2*math.log(1/alpha)/(2*radius**2)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--effect", type=float, required=True)
    p.add_argument("--margin", type=float, required=True)
    p.add_argument("--sd", type=float, required=True, help="development-only SD of paired cluster differences")
    p.add_argument("--alpha", type=float, default=0.025)
    p.add_argument("--target-power", type=float, default=0.80)
    p.add_argument("--hoeffding-radius", type=float, default=0.10)
    x = p.parse_args()
    n = required_clusters(x.effect, x.margin, x.sd, x.alpha, x.target_power)
    hn = hoeffding_required_clusters(x.hoeffding_radius, x.alpha)
    print(json.dumps({
        "status": "planning_only_not_confirmatory_analysis",
        "independent_unit": "highest defensible independent cluster",
        "normal_approximation": {
            "required_clusters": n, "assumed_effect": x.effect,
            "superiority_margin": x.margin, "development_sd": x.sd,
            "one_sided_alpha": x.alpha, "target_power": x.target_power,
            "approximate_power_at_n": approximate_power(n, x.effect, x.margin, x.sd, x.alpha)
        },
        "hoeffding_precision": {
            "bounds": [-1, 1], "desired_radius": x.hoeffding_radius,
            "required_clusters": hn, "radius_at_n": hoeffding_radius(hn, x.alpha)
        },
        "warnings": [
            "Use development-only nuisance estimates; never tune on confirmatory query labels.",
            "Normal approximation assumes independent cluster-level paired differences.",
            "Hoeffding precision is not power.",
            "Nested seeds/examples do not increase the independent cluster count.",
            "Freeze cluster definition, multiplicity, missingness, retention and stopping rules."
        ]
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
