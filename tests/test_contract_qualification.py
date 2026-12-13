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
