import unittest

from swarm_reason.arithmetic import arithmetic_errors


class ArithmeticTests(unittest.TestCase):
    def test_catches_inconsistent_intermediate_equality(self):
        errors = arithmetic_errors("Payoff: 0.8*(0.4*165) + 0.2*(0.6*-95) = 52.8 - 2.28 = **50.52**")
        self.assertEqual(len(errors), 1)
        self.assertIn("207/5", errors[0])

    def test_accepts_exact_and_rounded_arithmetic(self):
        self.assertEqual(arithmetic_errors("Net: 0.32 × 180 - 0.12 × 80 - 15 = 33\n10/3 = 3.33"), [])

    def test_checks_numeric_sides_after_a_symbolic_label(self):
        self.assertTrue(arithmetic_errors("P(H|+) = (0.4*0.8)/[(0.4*0.8)+(0.6*0.2)] = 0.32/0.4 = 0.8"))

    def test_skips_unsupported_or_ambiguous_expressions(self):
        for line in [
            "3x + 2 = 5",
            "4 ≈ 3.9",
            "2**3 = 8",
            "result = f(2)",
            "1/0 = 2",
            "A = B",
            "Ratio 16:9 = 1.78",
            "1:4 = 0.25",
            "Odds 3:1 = 3",
        ]:
            self.assertEqual(arithmetic_errors(line), [], line)
