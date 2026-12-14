import math
import unittest
from lab_config import TRACKS,estimate_cost,validate_budget,validate_plan,validate_preflight
class PlanTest(unittest.TestCase):
    def test_six(self):
        self.assertEqual(len(TRACKS),6)
        self.assertEqual(validate_plan(0),estimate_cost())
        self.assertLess(validate_plan(.25),.25)
    def test_budget(self):
        with self.assertRaises(ValueError): validate_plan(.01)
        with self.assertRaises(ValueError): validate_plan(-1)
    def test_budget_fails_closed_on_non_finite(self):
        for bad in (math.nan, math.inf, -math.inf, True, "1"):
            with self.assertRaises(ValueError): validate_plan(bad)
            with self.assertRaises(ValueError): validate_budget(bad, 0.1)
        self.assertEqual(validate_budget(0, 999.0), 999.0)  # explicit uncapped policy
    def test_preflight_contract(self):
        base={"python_import":True,"ptx_sm75":True,"mma_generation":True}
        self.assertTrue(validate_preflight(base,"m08"))
        with self.assertRaises(RuntimeError): validate_preflight({**base,"ptx_sm75":False},"m08")
        # A non-empty nested dict is not evidence of offline compilation.
        with self.assertRaises(RuntimeError):
            validate_preflight({**base,"memory_ptx":{"status":"ptxas_unavailable_gpu_jit_only"}},"m09")
        good={**base,"memory_ptx":{"status":"compiled_offline_not_gpu_jit_trace",
              "modules":{"bank":{"compiled":True}}}}
        self.assertTrue(validate_preflight(good,"m09"))
        with self.assertRaises(RuntimeError): validate_preflight(base,"m99")
    def test_tracks(self):
        for tracks in ((),("compute","compute"),("unknown",)):
            with self.assertRaises(ValueError): validate_plan(.25,tracks)
    def test_cost(self):
        self.assertAlmostEqual(estimate_cost(2,60),2*estimate_cost(1,60))
