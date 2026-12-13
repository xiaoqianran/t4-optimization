import unittest
from m12_profile.metrics import spread, window_metrics, window_with_bins

class MetricsTests(unittest.TestCase):
    def test_carry_accounting(self):
        records = [
            dict(execution_id="a", id="x", admitted=0, completed=2, completion_tokens=3, valid=True),
            dict(execution_id="b", id="y", admitted=1, completed=4, completion_tokens=5, valid=True),
            dict(execution_id="c", id="z", admitted=3, completed=5, completion_tokens=7, valid=True),
        ]
        admissions = [dict(execution_id=x["execution_id"], admitted=x["admitted"]) for x in records]
        got = window_metrics(records, admissions, 1, 4)
        self.assertEqual(got["valid"], 1)
        self.assertEqual(got["carry_in"], 1)
        self.assertEqual(got["carry_out"], 2)
        self.assertEqual(got["carry_in_tokens"], 3)
        self.assertEqual(got["carry_out_tokens"], 12)

    def test_bins_and_spread(self):
        records, admissions = [], []
        for i in range(6):
            row = dict(execution_id=str(i), id=str(i), admitted=i * 10, completed=i * 10 + 1,
                       completion_tokens=20, valid=True)
            records.append(row)
            admissions.append(dict(execution_id=str(i), admitted=i * 10))
        got = window_with_bins(records, admissions, 0, 60)
        self.assertEqual(len(got["bins"]), 3)
        self.assertEqual(got["tokens"], 120)
        self.assertEqual(spread([100, 102]), 2 / 101)

    def test_invalid_completion_not_credited(self):
        records = [dict(execution_id="x", id="x", admitted=0, completed=1,
                        completion_tokens=0, valid=False)]
        admissions = [dict(execution_id="x", admitted=0)]
        got = window_metrics(records, admissions, 0, 10)
        self.assertEqual(got["invalid"], 1)
        self.assertEqual(got["tokens"], 0)
        self.assertEqual(got["valid"], 0)

if __name__ == "__main__":
    unittest.main()
