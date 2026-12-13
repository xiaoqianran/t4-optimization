import unittest
from thermal_gate import screen


def data(clock2=750, temp2=75, util=99):
    return [{'index': 0, 't': i/4, 'utilization.gpu': util,
             'clocks.sm': 750 if i <= 40 else clock2,
             'temperature.gpu': 75 if i <= 40 else temp2}
            for i in range(1,81)]


class ThermalTests(unittest.TestCase):
    def test_stable(self):
        self.assertTrue(screen(data(),0)['stable'])
    def test_clock_drift(self):
        self.assertFalse(screen(data(clock2=700),0)['stable'])
    def test_temp_drift(self):
        self.assertFalse(screen(data(temp2=77),0)['stable'])
    def test_idle(self):
        self.assertFalse(screen(data(util=10),0)['stable'])
    def test_missing_fields(self):
        rows=data(); rows[1].pop('clocks.sm')
        self.assertFalse(screen(rows,0)['stable'])
    def test_gap_and_stale(self):
        rows=[r for r in data() if not 3<r['t']<7]
        self.assertFalse(screen(rows,0)['stable'])
        self.assertFalse(screen(data(),0,end=25)['stable'])
    def test_missing_gpu(self):
        self.assertFalse(screen(data(),1)['stable'])
    def test_duplicate_sample(self):
        rows=data(); rows.append(rows[-1].copy())
        self.assertFalse(screen(rows,0)['stable'])


if __name__ == '__main__':
    unittest.main()
