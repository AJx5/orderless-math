import os
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from orderless.solver import SolveError, solve  # noqa: E402


class SolverTests(unittest.TestCase):
    def test_exact_decimals(self):
        self.assertEqual(solve("x = 0.1 + 0.2\n? x").answer, Fraction(3, 10))

    def test_order_does_not_matter(self):
        a = solve("c = 20 - b\nb = 3 * a\na = 4.5\n? c").answer
        b = solve("a = 4.5\nb = 3 * a\nc = 20 - b\n? c").answer
        self.assertEqual(a, b)
        self.assertEqual(a, Fraction(13, 2))

    def test_unknown_on_either_side(self):
        self.assertEqual(solve("180 = speed * 2.5\n? speed").answer, 72)

    def test_reciprocal_unknown(self):
        self.assertEqual(solve("60 / t = 15\n? t").answer, 4)

    def test_linear_system(self):
        r = solve("a + c = 9\n12 * a + 7 * c = 88\n? a")
        self.assertEqual(r.answer, 5)
        self.assertIn("linear system", r.trace[0])

    def test_numeric_fallback(self):
        self.assertEqual(solve("x ** 2 = 49\n? x").answer, 7)

    def test_percent(self):
        self.assertEqual(solve("p = 40 * (1 - 15%)\n? p").answer, 34)

    def test_answer_expression(self):
        self.assertEqual(solve("l = 2 * w + 3\n2 * (l + w) = 54\n? l * w").answer, 152)

    def test_missing_question_line(self):
        with self.assertRaises(SolveError):
            solve("x = 3")

    def test_contradiction(self):
        with self.assertRaises(SolveError):
            solve("x = 2\nx = 3\n? x")

    def test_underdetermined(self):
        with self.assertRaises(SolveError):
            solve("x + y = 2\n? x")

    def test_rejects_code(self):
        with self.assertRaises(SolveError):
            solve("x = __import__('os').getcwd()\n? x")


if __name__ == "__main__":
    unittest.main()
