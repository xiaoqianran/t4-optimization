import json
import tempfile
import unittest
from pathlib import Path
from analyze_m12 import analyze

class AnalyzeTests(unittest.TestCase):
    def test_trace_correlation_and_kernel_union(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diag").mkdir()
            (root / "trace").mkdir()
            rows = [
                {"event": "scheduler_step", "signature": "s", "occurrence": 1,
                 "phase": "decode", "tokens": {"prefill": 0, "decode": 3, "unknown": 0},
                 "total": 3, "kv_usage": 0.2, "preemptions": 0, "waiting": 1},
                {"event": "runner_execute", "signature": "s", "occurrence": 1},
                {"event": "runner_batch", "signature": "s", "occurrence": 1,
                 "logical": 3, "padded": 4, "mode": "PIECEWISE"},
                {"event": "scheduler_cpu", "signature": "s", "occurrence": 1, "duration_ns": 1000},
            ]
            (root / "diag" / "diag-1.json").write_text(json.dumps({"rows": rows, "dropped": 0}))
            events = [
                {"ph": "X", "cat": "user_annotation", "name": "PHASE14_STEP|s|1", "ts": 0, "dur": 10, "pid": 1, "tid": 1},
                {"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": 2, "dur": 1, "pid": 1, "tid": 1, "args": {"correlation": 7}},
                {"ph": "X", "cat": "kernel", "name": "cutlass_kernel", "ts": 20, "dur": 5, "pid": 2, "tid": 1, "args": {"correlation": 7}},
                {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 1, "pid": 1, "tid": 1,
                 "args": {"Input Dims": [[2, 3], [3, 4]], "Input type": ["Half", "Half"]}},
            ]
            (root / "trace" / "trace.json").write_text(json.dumps({"traceEvents": events}))
            result = analyze(root)
            self.assertEqual(result["nonempty_scheduler_steps"], 1)
            self.assertEqual(result["matched_batches"], 1)
            self.assertEqual(result["phase"]["decode"]["padding_fraction"], 0.25)
            kernel = result["kernel_summaries"][0]
            self.assertEqual(kernel["kernel_event_count"], 1)
            self.assertEqual(kernel["kernel_active_union_us"], 5)
            self.assertEqual(kernel["shape_derived_matmul_estimates"][0]["flops_estimate"], 48)

if __name__ == "__main__":
    unittest.main()
