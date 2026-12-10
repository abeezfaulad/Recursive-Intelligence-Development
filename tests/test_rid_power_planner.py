import unittest
from rid.benchmarks.power_planner import (
    approximate_power, hoeffding_radius, hoeffding_required_clusters,
    required_clusters,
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

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            required_clusters(0.1, 0.1, 0.5)
        with self.assertRaises(ValueError):
            required_clusters(0.2, 0.1, 0.0)


if __name__ == "__main__":
    unittest.main()
