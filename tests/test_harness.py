import unittest

from harness import (
    CUBLAS_DISCRIMINATOR_SHAPES,
    REAL_GEMM_SHAPES,
    new_run_state,
    rows_complete,
    run_outcome,
    set_stage,
    valid_row,
    validate_attention_case,
    validate_int4_case,
)


class HarnessTest(unittest.TestCase):
    def test_valid_row_contract(self):
        self.assertTrue(valid_row({"status": "pass"}))
        self.assertTrue(valid_row({"full_correct": True}))
        self.assertTrue(valid_row({"sampled_correct": True}))
        self.assertFalse(valid_row({"status": "pass", "error": "boom"}))
        self.assertFalse(valid_row({"full_correct": False, "status": "pass"}))
        self.assertFalse(valid_row({}))
        self.assertFalse(valid_row("pass"))

    def test_rows_complete_no_any_pass(self):
        good = [{"track": "a", "rows": [{"status": "pass"}]}]
        self.assertTrue(rows_complete(good, ("a",)))
        mixed = [{"track": "a", "rows": [{"status": "pass"}, {"status": "error"}]}]
        self.assertFalse(rows_complete(mixed, ("a",)))
        self.assertFalse(rows_complete(good, ("a", "b")))
        self.assertFalse(rows_complete([{"track": "a", "fatal": "x", "rows": []}], ("a",)))

    def test_stage_outcome_separates_analysis(self):
        state = new_run_state("T1")
        for stage in ("execute", "archive", "release"):
            set_stage(state, stage, "pass")
        set_stage(state, "analyze", "failed")
        self.assertEqual(run_outcome(state), "complete_analysis_partial")
        set_stage(state, "analyze", "pass")
        self.assertEqual(run_outcome(state), "complete")
        set_stage(state, "release", "failed")
        self.assertEqual(run_outcome(state), "failed")
        with self.assertRaises(ValueError):
            set_stage(state, "bogus", "pass")

    def test_shape_registry(self):
        self.assertEqual(len(REAL_GEMM_SHAPES), 12)
        self.assertTrue(set(CUBLAS_DISCRIMINATOR_SHAPES) <= set(REAL_GEMM_SHAPES))

    def test_dispatch_guards(self):
        validate_attention_case((256, 256, 64, 2, 2, 0, 64))
        with self.assertRaises(ValueError):
            validate_attention_case((256, 256, 32, 2, 2, 0, 64))
        with self.assertRaises(ValueError):
            validate_attention_case((256, 256, 64, 3, 2, 0, 64))
        validate_int4_case((16, 128, 1024, 75))
        with self.assertRaises(ValueError):
            validate_int4_case((15, 128, 1024, 75))
        with self.assertRaises(ValueError):
            validate_int4_case((16, 128, 1000, 75))


if __name__ == "__main__":
    unittest.main()
