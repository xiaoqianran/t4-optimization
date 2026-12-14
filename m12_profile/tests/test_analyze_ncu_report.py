import unittest

from m12_profile.analyze_ncu_report import analyze_report


class AnalyzeNcuReportTests(unittest.TestCase):
    def test_extracts_two_real_kernel_profiles_and_grid_underfill(self):
        header = [
            "Kernel Name", "Grid Size", "Block Size", "device__attribute_multiprocessor_count",
            "gpu__time_duration.avg", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_tensor_op_imma.avg.pct_of_peak_sustained_elapsed",
            "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_elapsed",
            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "dram__bytes.sum.per_second",
            "gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed",
            "lts__t_sector_hit_rate.pct", "l1tex__t_sector_hit_rate.pct",
            "launch__registers_per_thread", "launch__shared_mem_per_block",
            "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
            "derived__local_spilling_requests", "inst_executed",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
        ]
        names = [
            "void cutlass::Kernel2<cutlass::gemm::GemmShape<128, 128, 64>>(Params)",
            "void cutlass::Kernel2<cutlass::gemm::GemmShape<128, 128, 128>>(Params)",
        ]
        rows = [
            [names[0], "(1024, 1, 1)", "(128, 1, 1)", "40", "4.7", "63.06", "62.61", "0",
             "32.52", "103.85", "42.47", "91.46", "0.36", "254", "32.768", "2", "2", "0",
             "151466024", "25.89"],
            [names[1], "(32, 1, 1)", "(256, 1, 1)", "40", "0.23", "46.39", "46.11", "0",
             "45.38", "120.57", "26.88", "73.58", "0.29", "253", "65.536", "1", "1", "0",
             "4852944", "30.49"],
        ]
        import csv
        import io
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
        details = (
            "void cutlass::Kernel2<cutlass::gemm::GemmShape<128, 128, 64>> (1024, 1, 1)x(128, 1, 1)\n"
            "This kernel's theoretical occupancy (25.0%) is limited by registers and shared memory.\n"
            "void cutlass::Kernel2<cutlass::gemm::GemmShape<128, 128, 128>> (32, 1, 1)x(256, 1, 1)\n"
            "The grid for this launch is configured to execute only 32 blocks, which is less than the GPU's 40 multiprocessors.\n"
            "This kernel's theoretical occupancy (25.0%) is limited by registers and shared memory.\n"
            "Data collection happened without fixed GPU frequencies."
        )
        trace_analysis = {
            "trace_joined_int8_gemm": {
                "matched_invocations": 384,
                "aggregate_tops": 32.864,
                "shape_configurations": 12,
            }
        }
        result = analyze_report(stream.getvalue(), details, trace_analysis=trace_analysis)
        self.assertEqual(result["kernel_count"], 2)
        self.assertEqual(result["kernels"][0]["tensor_imma_pct_peak_elapsed"], 62.61)
        self.assertEqual(result["kernels"][0]["theoretical_occupancy_pct"], 25.0)
        self.assertFalse(result["kernels"][0]["grid_underfills_sm_count"])
        self.assertTrue(result["kernels"][1]["grid_underfills_sm_count"])
        self.assertEqual(result["kernels"][1]["shared_memory_kbyte_per_block"], 65.536)
        self.assertEqual(result["kernels"][1]["shared_memory_bytes_per_block"], 65536)
        self.assertTrue(result["fixed_frequency_warning"])
        self.assertEqual(
            result["trace_joined_int8_gemm"]["matched_invocations"], 384
        )
        self.assertTrue(any(
            "raw diagnostics only" in line for line in result["interpretation"]
        ))

    def _csv(self, rows):
        import csv
        import io
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(["Kernel Name", "Grid Size", "Block Size"])
        writer.writerows(rows)
        return stream.getvalue()

    def test_rejects_wrong_tile_set(self):
        details = (
            "void cutlass::Kernel2<GemmShape<128, 128, 64>>\n"
            "theoretical occupancy (25.0%)\n"
            "void cutlass::Kernel2<GemmShape<64, 64, 64>>\n"
            "theoretical occupancy (50.0%)\n"
        )
        text = self._csv([
            ["void Kernel2<GemmShape<128, 128, 64>>", "(1024, 1, 1)", "(128, 1, 1)"],
            ["void Kernel2<GemmShape<64, 64, 64>>", "(32, 1, 1)", "(256, 1, 1)"],
        ])
        with self.assertRaises(ValueError):
            analyze_report(text, details)

    def test_rejects_missing_required_counters(self):
        details = (
            "void cutlass::Kernel2<GemmShape<128, 128, 64>>\n"
            "theoretical occupancy (25.0%)\n"
            "void cutlass::Kernel2<GemmShape<128, 128, 128>>\n"
            "theoretical occupancy (25.0%)\n"
        )
        text = self._csv([
            ["void Kernel2<GemmShape<128, 128, 64>>", "(1024, 1, 1)", "(128, 1, 1)"],
            ["void Kernel2<GemmShape<128, 128, 128>>", "(32, 1, 1)", "(256, 1, 1)"],
        ])
        with self.assertRaisesRegex(ValueError, "required NCU counters"):
            analyze_report(text, details)


if __name__ == "__main__":
    unittest.main()
