import unittest

from evaluation.analyze_paired_performance import holm_adjust


class HolmTests(unittest.TestCase):
    def test_adjustment_preserves_original_order(self):
        self.assertEqual(holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])

    def test_adjustment_is_capped(self):
        self.assertEqual(holm_adjust([0.8, 0.9]), [1.0, 1.0])

if __name__ == "__main__":
    unittest.main()
