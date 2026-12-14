import unittest

from m12_profile.analyze_m12_01 import attribute_kernel_events, exclusive_union


class AnalyzeM1201Tests(unittest.TestCase):
    def test_gpu_mirror_is_not_a_second_cpu_scope(self):
        events = [
            {"ph": "X", "cat": "user_annotation", "name": "PHASE14_STEP|sig|1",
             "pid": 10, "tid": 10, "ts": 100, "dur": 20},
            {"ph": "X", "cat": "gpu_user_annotation", "name": "PHASE14_STEP|sig|1",
             "pid": 0, "tid": 7, "ts": 100, "dur": 20},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
             "pid": 10, "tid": 10, "ts": 110, "dur": 1, "args": {"correlation": 7}},
            {"ph": "X", "cat": "kernel", "name": "test_kernel",
             "pid": 0, "tid": 7, "ts": 200, "dur": 5, "args": {"correlation": 7}},
        ]
        rows, meta = attribute_kernel_events(events, {("sig", "1"): "mixed"})
        self.assertEqual(rows[0]["phase"], "mixed")
        self.assertEqual(meta["annotations"]["cpu_phase14_step"], 1)
        self.assertEqual(meta["annotations"]["gpu_mirrored_phase14_step"], 1)
        self.assertEqual(meta["reasons"]["unique_phase_launch"], 1)

    def test_launch_outside_scope_is_not_missing_correlation(self):
        events = [
            {"ph": "X", "cat": "user_annotation", "name": "PHASE14_STEP|sig|1",
             "pid": 10, "tid": 10, "ts": 100, "dur": 20},
            {"ph": "X", "cat": "cuda_driver", "name": "cuLaunchKernel",
             "pid": 10, "tid": 10, "ts": 150, "dur": 1, "args": {"correlation": 8}},
            {"ph": "X", "cat": "kernel", "name": "outside_kernel",
             "pid": 0, "tid": 7, "ts": 250, "dur": 9, "args": {"correlation": 8}},
        ]
        rows, meta = attribute_kernel_events(events, {("sig", "1"): "mixed"})
        self.assertEqual(rows[0]["reason"], "outside_phase_scope")
        self.assertEqual(meta["reasons"]["outside_phase_scope"], 1)
        self.assertNotIn("no_cpu_launch_correlation", meta["reasons"])

    def test_overlapping_cpu_scopes_are_ambiguous(self):
        events = [
            {"ph": "X", "cat": "user_annotation", "name": "PHASE14_STEP|a|1",
             "pid": 10, "tid": 10, "ts": 100, "dur": 30},
            {"ph": "X", "cat": "user_annotation", "name": "PHASE14_STEP|b|1",
             "pid": 10, "tid": 10, "ts": 110, "dur": 30},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
             "pid": 10, "tid": 10, "ts": 115, "dur": 1, "args": {"correlation": 9}},
            {"ph": "X", "cat": "kernel", "name": "ambiguous_kernel",
             "pid": 0, "tid": 7, "ts": 215, "dur": 9, "args": {"correlation": 9}},
        ]
        rows, meta = attribute_kernel_events(
            events, {("a", "1"): "mixed", ("b", "1"): "decode"}
        )
        self.assertEqual(rows[0]["reason"], "ambiguous_phase_scope")
        self.assertEqual(meta["reasons"]["ambiguous_phase_scope"], 1)

    def test_exclusive_union_preserves_overlap(self):
        rows = [
            {"ts": 0, "dur": 10, "phase": "mixed"},
            {"ts": 5, "dur": 10, "phase": "decode"},
        ]
        self.assertEqual(exclusive_union(rows), {"mixed": 5, "overlap": 5, "decode": 5})


if __name__ == "__main__":
    unittest.main()
