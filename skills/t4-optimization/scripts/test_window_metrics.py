import unittest
from window_metrics import audit


def row(i, g=0, a=0, b=1, valid=True, corpus='x'):
    return dict(execution_id=i, corpus_id=corpus, gpu=g, admitted=a, completed=b,
                completion_tokens=10, finish_reason='stop' if valid else 'length', valid=valid)


class Tests(unittest.TestCase):
    def test_boundary_and_carry(self):
        rows = [row('a', a=0, b=10), row('b', a=10, b=30), row('c', a=40, b=70)]
        x = audit(rows, ['a','b','c'],10,70,20)
        self.assertEqual(x['per_gpu']['0']['tokens'],20)
        self.assertEqual(x['per_gpu']['0']['carry_in'],1)
        self.assertEqual(x['per_gpu']['0']['overrun'],1)
        self.assertEqual([b['per_gpu']['0']['valid'] for b in x['blocks']],[1,1,0])
    def test_duplicate(self):
        with self.assertRaises(ValueError):audit([row('a'),row('a')],['a'],0,60)
    def test_missing(self):
        with self.assertRaises(ValueError):audit([row('a')],['a','b'],0,60)
    def test_failure_outside_window(self):
        x=audit([row('a',a=1,b=70,valid=False)],['a'],0,60)
        self.assertFalse(x['complete_valid_ledger'])
    def test_repeated_corpus(self):
        x=audit([row('a'),row('b'),row('c',g=1)],['a','b','c'],0,60)
        self.assertEqual(x['per_gpu']['0']['unique_corpus_ids'],1)
        self.assertEqual(x['per_gpu']['0']['valid'],2)
    def test_bad_time(self):
        with self.assertRaises(ValueError):audit([row('a',a=2,b=1)],['a'],0,60)
    def test_final_partial_block(self):
        self.assertEqual(audit([],[],0,45)['blocks'][-1]['end'],45)

if __name__=='__main__':unittest.main()
