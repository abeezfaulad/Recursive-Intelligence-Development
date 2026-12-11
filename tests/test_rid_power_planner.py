import unittest
import math
from rid.benchmarks.power_planner import (
    approximate_power, hoeffding_radius, hoeffding_required_clusters,
    required_clusters, hoeffding_joint_required_clusters,
)


class PowerPlannerTests(unittest.TestCase):
    def test_required_n_reaches_target_power(self):
        n = required_clusters(0.20, 0.05, 0.50, 0.025, 0.80)
        self.assertGreaterEqual(approximate_power(n, 0.20, 0.05, 0.50, 0.025), 0.80)
        self.assertLess(approximate_power(n-1, 0.20, 0.05, 0.50, 0.025), 0.80)

    def test_hoeffding_count_meets_radius(self):
        n = hoeffding_required_clusters(0.10, 0.025)
        self.assertLessEqual(hoeffding_radius(n, 0.025), 0.10)
        self.assertGreater(hoeffding_radius(n-1, 0.025), 0.10)

    def test_analyzer_compatible_joint_power_bound(self):
        plan = hoeffding_joint_required_clusters(
            benefit_effect=0.20, benefit_margin=0.05,
            retention_mean=0.01, retention_margin=0.10,
            alpha=0.025, target_power=0.80,
        )
        self.assertGreaterEqual(plan["required_clusters"], plan["benefit_required_clusters"])
        self.assertGreaterEqual(plan["required_clusters"], plan["retention_required_clusters"])
        self.assertEqual(plan["target_joint_power_lower_bound"], 0.80)
        self.assertEqual(plan["alpha_per_claim"], 0.0125)
        # Reconstruct the sufficient bound at n; n-1 must fail at least
        # one of the two strict analyzer decision requirements.
        beta_each = (1 - 0.80) / 2
        alpha_each = 0.025 / 2
        multiplier = (math.sqrt(math.log(1/alpha_each)) + math.sqrt(math.log(1/beta_each)))**2 / 2
        n = plan["required_clusters"]
        benefit_n = math.floor(4.0 * multiplier / (0.20-0.05)**2) + 1
        retention_n = math.floor(1.0 * multiplier / (0.10-0.01)**2) + 1
        self.assertEqual(n, max(benefit_n, retention_n))

    def test_rejects_infeasible_joint_power_alternative(self):
        with self.assertRaises(ValueError):
            hoeffding_joint_required_clusters(0.05, 0.05, 0.01, 0.10)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            required_clusters(0.1, 0.1, 0.5)
        with self.assertRaises(ValueError):
            required_clusters(0.2, 0.1, 0.0)


class ExtremeAlphaPowerPlannerTests(unittest.TestCase):
    def test_extreme_alpha_is_numerically_stable(self):
        alpha = 1e-309
        n = required_clusters(0.20, 0.05, 0.50, alpha, 0.80)
        self.assertGreaterEqual(approximate_power(n, 0.20, 0.05, 0.50, alpha), 0.80)
        self.assertTrue(math.isfinite(hoeffding_radius(3, alpha)))
        self.assertGreater(hoeffding_required_clusters(0.10, alpha), 0)
        plan = hoeffding_joint_required_clusters(
            0.20, 0.05, 0.01, 0.10, alpha=alpha, target_power=0.80
        )
        self.assertGreater(plan["required_clusters"], 0)

    def test_joint_planner_fails_closed_when_alpha_split_underflows(self):
        with self.assertRaisesRegex(ValueError, "allocation underflowed"):
            hoeffding_joint_required_clusters(
                0.20, 0.05, 0.01, 0.10,
                alpha=float.fromhex("0x0.0000000000001p-1022"),
                target_power=0.80,
            )


if __name__ == "__main__":
    unittest.main()
