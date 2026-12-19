from dataclasses import replace
import unittest

from residual_assembly.contracts import OPERATIONS
from residual_assembly.contracts.qualification import _RECORDED, measurements


class QualificationTests(unittest.TestCase):
    def test_records_resolve_and_exhaustive_is_not_a_sample(self):
        self.assertTrue(_RECORDED.keys() <= OPERATIONS.keys())
        digit, = measurements("python.digit")
        self.assertEqual(digit["successes"], digit["trials"])
        self.assertNotIn("pointwise_95_lower", digit)
        self.assertEqual(measurements("native.generate"), [])

    def test_measured_domains_and_family_count(self):
        rows = measurements("residual_lookup.literal_space_reset")
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["simultaneous_95_lower"] >= .99 for row in rows))
        host, = measurements("evidence.handoff")
        self.assertGreater(host["pointwise_95_lower"], .99)
        self.assertLess(host["simultaneous_95_lower"], .99)
        self.assertLess(measurements("search.read")[0]["pointwise_95_lower"], .5)

    def test_fixed_panels_separate_final_selection_from_the_full_chain(self):
        result, = measurements("literal.return_lf")
        self.assertEqual(result["method"], "fixed_panel")
        self.assertNotIn("pointwise_95_lower", result)
        search = [r for r in measurements("search.read") if r["method"] == "fixed_panel"]
        self.assertEqual([(r["successes"], r["trials"]) for r in search], [(8, 8), (7, 8)])

    def test_stability_is_scoped_to_an_explicit_operation_decision(self):
        boundary = OPERATIONS["literal.return_lf"]
        self.assertEqual(boundary.stability, "stable")
        self.assertEqual(boundary.status, "compiled")
        self.assertEqual(OPERATIONS["literal.retry_fitted"].stability, "stable")
        self.assertEqual(OPERATIONS["search.read.relation"].stability, "stable")
        self.assertIsNone(OPERATIONS["search.read"].stability)
        scoped = measurements("search.read.relation")
        self.assertEqual([(r["successes"], r["trials"]) for r in scoped], [(8, 8), (7, 8)])
        self.assertEqual(OPERATIONS["literal.single_head"].stability, "experimental")
        self.assertEqual(boundary.stable_since, "0.1.0")
        for value in (None, "1", "00.1.0", "v0.1.0"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "language version"):
                replace(boundary, stable_since=value)
        with self.assertRaisesRegex(ValueError, "Only admitted"):
            replace(boundary, stability="experimental")
        with self.assertRaisesRegex(ValueError, "Unknown operation stability"):
            replace(boundary, stability="compiled")
