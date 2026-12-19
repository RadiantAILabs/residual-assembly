import math
import unittest

from residual_assembly.language.reliability import lower_bound, score_panel


def panel(families):
    return dict(contract="search.return.v1", checkpoint="fixture", protocol="panel-v1",
                target=0.99, alpha=0.05, families=families)


def outcomes(name, worlds, variants):
    return [dict(family=name, world=i, variant=v, passed=True) for i in range(worlds) for v in variants]


class ReliabilityTests(unittest.TestCase):
    def test_exact_bounds(self):
        self.assertEqual(lower_bound(0, 12), 0)
        self.assertLess(lower_bound(298, 298), .99)
        self.assertGreater(lower_bound(299, 299), .99)
        self.assertAlmostEqual(lower_bound(1, 2), 1 - math.sqrt(.95))
        self.assertAlmostEqual(lower_bound(2, 3), .13535036217158378, places=12)

    def test_multiple_families(self):
        spec = dict(worlds=299, variants=["clean", "reworded"])
        plan = panel({"words": spec, "mixed": spec})
        rows = outcomes("words", 299, spec["variants"]) + outcomes("mixed", 299, spec["variants"])
        report = score_panel(plan, rows)
        self.assertFalse(report["all_families_meet_target"])
        self.assertEqual(report["families"]["words"]["passed_worlds"], 299)
        self.assertGreater(report["families"]["words"]["pointwise_lower"], .99)
        self.assertLess(report["families"]["words"]["simultaneous_lower"], .99)

    def test_incomplete_and_failed_variants(self):
        spec = dict(worlds=2, variants=["positive", "missing", "conflict"])
        rows = outcomes("binding", 2, spec["variants"])
        rows[1]["passed"] = False
        report = score_panel(panel({"binding": spec}), rows[:-1])["families"]["binding"]
        self.assertEqual((report["passed_worlds"], report["known_failed_worlds"], report["incomplete_worlds"]),
                         (0, 1, 1))
        self.assertIsNone(report["pointwise_lower"])

    def test_invalid_receipts(self):
        plan = panel({"one": dict(worlds=2, variants=["a"])})
        row = outcomes("one", 1, ["a"])[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score_panel(plan, [row, row])
        for key, val in (("variant", "b"), ("world", True), ("world", 2), ("passed", 1), ("family", "two")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                score_panel(plan, [row | {key: val}])
