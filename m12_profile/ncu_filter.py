"""Nsight Compute name filters for the exact SM75 CUTLASS kernels."""
import re


NCU_KERNEL_NAME_REGEX = (
    r".*Kernel2<.*GemmShape<\(int\)128, \(int\)128, \(int\)(64|128)>.*"
)
NCU_KERNEL_ID_FILTER = f"::regex:{NCU_KERNEL_NAME_REGEX}:400"
NCU_CLOCK_CONTROL = "none"
NCU_PIPELINE_BOOST_STATE = "dynamic"
NCU_TARGET_NAME_PATTERNS = {
    "GemmShape<(int)128, (int)128, (int)64>":
        r"cutlass::gemm::GemmShape<\(int\)128, \(int\)128, \(int\)64>",
    "GemmShape<(int)128, (int)128, (int)128>":
        r"cutlass::gemm::GemmShape<\(int\)128, \(int\)128, \(int\)128>",
}


def match_ncu_variants(profiled_names: list[str]) -> dict[str, bool]:
    return {
        label: any(re.search(pattern, name) for name in profiled_names)
        for label, pattern in NCU_TARGET_NAME_PATTERNS.items()
    }
