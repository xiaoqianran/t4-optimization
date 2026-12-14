"""Static contracts that must hold before any GPU allocation.

These read source text because m12_ncu_modal imports modal, which is not
installed in the CPU test environment; the values under test are literals.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class M12ContractTest(unittest.TestCase):
    def test_input_hash_is_full_sha256_and_matches_hot20(self):
        modal_src = (ROOT / "m12_ncu_modal.py").read_text()
        harness_src = (ROOT / "harness.py").read_text()
        match = re.search(r'EXPECTED_INPUT_SHA256 = "([0-9a-f]+)"', harness_src)
        self.assertIsNotNone(match)
        self.assertEqual(len(match.group(1)), 64)
        hot20 = (ROOT / "m12_profile/phase20/hot20.py").read_text()
        expected = re.search(r'"dev":"([0-9a-f]{64})"', hot20)
        self.assertIsNotNone(expected)
        self.assertEqual(match.group(1), expected.group(1))
        # The workload gate must compare against the same constant.
        self.assertIn('workload.get("input_sha256") == EXPECTED_INPUT_SHA256', modal_src)

    def test_import_probe_and_fallback_present(self):
        src = (ROOT / "m12_ncu_modal.py").read_text()
        self.assertIn('"--import", "/nonexistent-t4-preflight-probe.ncu-rep"', src)
        self.assertIn('"--page", "raw", "--csv"', src)
        # Post-processing failure downgrades to partial, never destroys summary.
        self.assertIn("Post-processing failure downgrades to partial", src)

    def test_run_modal_fail_closed(self):
        src = (ROOT / "run_modal.sh").read_text()
        self.assertNotIn('|| echo "[]"', src)  # query failure is not "empty"
        self.assertNotIn("findall", src)  # no log-guessed App ID
        self.assertIn("WALL >= 1", src)
        self.assertIn('--budget "$BUDGET"', src)


if __name__ == "__main__":
    unittest.main()
