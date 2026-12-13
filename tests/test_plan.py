import unittest
from lab_config import TRACKS,estimate_cost,validate_plan
class PlanTest(unittest.TestCase):
    def test_six(self):
        self.assertEqual(len(TRACKS),6)
        self.assertEqual(validate_plan(0),estimate_cost())
        self.assertLess(validate_plan(.25),.25)
    def test_budget(self):
        with self.assertRaises(ValueError): validate_plan(.01)
        with self.assertRaises(ValueError): validate_plan(-1)
    def test_tracks(self):
        for tracks in ((),("compute","compute"),("unknown",)):
            with self.assertRaises(ValueError): validate_plan(.25,tracks)
    def test_cost(self):
        self.assertAlmostEqual(estimate_cost(2,60),2*estimate_cost(1,60))
