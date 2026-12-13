import unittest
from evaluate_runs import summarize


def row(name, rep, tps, quality=46.5, valid=1994):
    return dict(strategy=name,rep=rep,tps=tps,sentences_s=tps/26,valid=valid,requests=1994,chrf=quality)

class EvaluationTests(unittest.TestCase):
    def test_repeated_gain(self):
        runs=[row('equal',0,4000),row('equal',1,4100),row('weighted',0,4200),row('weighted',1,4300)]
        self.assertTrue(summarize(runs)['weighted']['passes_screen'])
    def test_confounded_and_invalid(self):
        b=[row('equal',0,4000),row('equal',1,4100)]
        self.assertFalse(summarize(b+[row('dynamic',0,4300),row('dynamic',1,4050)])['dynamic']['passes_screen'])
        self.assertFalse(summarize(b+[row('dynamic',0,4300,46),row('dynamic',1,4400)])['dynamic']['passes_screen'])
        self.assertFalse(summarize(b+[row('dynamic',0,4300,valid=1993),row('dynamic',1,4400)])['dynamic']['passes_screen'])
    def test_repetition_checks(self):
        b=[row('equal',0,4000),row('equal',1,4100)]
        with self.assertRaises(ValueError):summarize(b+[row('dynamic',0,4200)])
        with self.assertRaises(ValueError):summarize(b+[row('equal',0,4300)])
    def test_gate_and_count_validation(self):
        b=[row('equal',0,4000),row('equal',1,4100)]
        for gate in (float('nan'), float('inf'), -0.1):
            with self.assertRaises(ValueError): summarize(b, gain_gate=gate)
            with self.assertRaises(ValueError): summarize(b, quality_gate=gate)
        with self.assertRaises(ValueError): summarize(b, baseline='absent')
        with self.assertRaises(ValueError): summarize([dict(b[0], valid=1993.5), b[1]])
        with self.assertRaises(ValueError): summarize([dict(b[0], requests=True), b[1]])
    def test_noninferiority_not_exact_equivalence(self):
        b=[row('equal',0,4000),row('equal',1,4100)]
        c=[row('weighted',0,4200,47.0),row('weighted',1,4300,47.0)]
        self.assertTrue(summarize(b+c)['weighted']['passes_screen'])
if __name__=='__main__':unittest.main()
