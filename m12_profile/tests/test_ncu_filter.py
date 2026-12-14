import unittest

from m12_profile.ncu_filter import (
    NCU_KERNEL_ID_FILTER,
    NCU_KERNEL_NAME_REGEX,
    NCU_CLOCK_CONTROL,
    NCU_PIPELINE_BOOST_STATE,
    match_ncu_variants,
)


class NcuFilterTests(unittest.TestCase):
    def test_filter_matches_real_demangled_t4_cutlass_kernel_names(self):
        mixed = (
            "void cutlass::Kernel2<enable_sm75_to_sm80<cutlass::gemm::kernel::DefaultGemmWithVisitor<"
            "signed char, cutlass::arch::Sm75, cutlass::gemm::GemmShape<(int)128, (int)128, (int)64>, "
            "cutlass::gemm::GemmShape<(int)64, (int)64, (int)64>>>>(T1::Params)"
        )
        decode = (
            "void cutlass::Kernel2<enable_sm75_to_sm80<cutlass::gemm::kernel::DefaultGemmWithVisitor<"
            "signed char, cutlass::arch::Sm75, cutlass::gemm::GemmShape<(int)128, (int)128, (int)128>, "
            "cutlass::gemm::GemmShape<(int)64, (int)64, (int)64>>>>(T1::Params)"
        )
        unrelated = (
            "void cutlass::Kernel2<enable_sm75_to_sm80<cutlass::gemm::kernel::DefaultGemmWithVisitor<"
            "signed char, cutlass::arch::Sm75, cutlass::gemm::GemmShape<(int)32, (int)128, (int)64>>>>"
        )
        self.assertEqual(
            match_ncu_variants([mixed, decode, unrelated]),
            {
                "GemmShape<(int)128, (int)128, (int)64>": True,
                "GemmShape<(int)128, (int)128, (int)128>": True,
            },
        )
        self.assertIn(":400", NCU_KERNEL_ID_FILTER)
        self.assertIn(r"\(int\)128", NCU_KERNEL_NAME_REGEX)
        self.assertNotIn(":", NCU_KERNEL_NAME_REGEX)
        self.assertEqual(NCU_CLOCK_CONTROL, "none")
        self.assertEqual(NCU_PIPELINE_BOOST_STATE, "dynamic")

    def test_empty_or_unmatched_profile_is_not_complete(self):
        self.assertEqual(
            match_ncu_variants(["void other_kernel()"]),
            {
                "GemmShape<(int)128, (int)128, (int)64>": False,
                "GemmShape<(int)128, (int)128, (int)128>": False,
            },
        )


if __name__ == "__main__":
    unittest.main()
