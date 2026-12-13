import heapq,random,unittest
from balance import Dispatcher,weighted_partition

def simulate(tasks,rates):
    d=Dispatcher(tasks,rates,lambda t:t['cost'],minimum=256,maximum=768,target_seconds=3)
    queue=[];counts=[0]*len(rates);end=0
    def schedule(g,now):
        chunk=d.claim(g)
        if chunk:
            speed=rates[g]*(.85 if g==0 and now>5 else 1)
            dt=sum(t['cost'] for t in chunk)/speed
            heapq.heappush(queue,(now+dt,g,dt,chunk))
    for g in range(len(rates)):schedule(g,0)
    while queue:
        end,g,dt,chunk=heapq.heappop(queue);d.complete(g,[t['id'] for t in chunk],dt);counts[g]+=len(chunk);schedule(g,end)
    return d.verify(),counts,end
class Test(unittest.TestCase):
    def setUp(self):
        rng=random.Random(42);self.tasks=[{'id':i,'cost':rng.randint(20,80)} for i in range(10000)]
    def test_weighted(self):
        groups=weighted_partition(self.tasks,[2250,2724],lambda t:t['cost']);self.assertEqual(len({t['id'] for g in groups for t in g}),10000);self.assertEqual(sum(map(len,groups)),10000);self.assertGreater(len(groups[1]),len(groups[0]))
    def test_drift(self):
        n,counts,end=simulate(self.tasks,[2250,2724]);self.assertEqual(n,10000);self.assertGreater(counts[1],counts[0]);print('Synthetic correctness only:',counts,round(end,3))
    def test_invalid(self):
        d=Dispatcher(self.tasks[:3],[1,2],lambda t:t['cost']);chunk=d.claim(0)
        with self.assertRaises(ValueError):d.complete(0,[chunk[0]['id']],1)
        with self.assertRaises(ValueError):d.verify()
        with self.assertRaises(ValueError):Dispatcher(self.tasks[:1]*2,[1,2],lambda t:t['cost'])
    def test_duplicate_ack_and_recovery(self):
        d=Dispatcher(self.tasks[:10],[100,200],lambda t:t['cost'],minimum=1,maximum=4,target_seconds=1)
        chunk=d.claim(0); ids=[t['id'] for t in chunk]
        with self.assertRaises(ValueError):d.claim(0)
        with self.assertRaises(ValueError):d.complete(0,ids+[ids[0]],1)
        with self.assertRaises(ValueError):d.complete(0,ids,0)
        d.complete(0,ids,1)
        with self.assertRaises(ValueError):d.complete(0,ids,1)
        while d.pending:
            b=d.claim(1);d.complete(1,[t['id'] for t in b],1)
        self.assertEqual(d.verify(),10)
    def test_bounds(self):
        for rates in ([0,1],[float('nan'),1],[]):
            with self.assertRaises(ValueError):Dispatcher(self.tasks[:2],rates,lambda t:t['cost'])
        d=Dispatcher(self.tasks[:10],[100,200],lambda t:t['cost'],minimum=3,maximum=4,target_seconds=1)
        sizes=[]
        while d.pending:
            b=d.claim(0);sizes.append(len(b));d.complete(0,[t['id'] for t in b],1)
        self.assertTrue(all(3<=x<=4 for x in sizes[:-1]));self.assertLessEqual(sizes[-1],4);self.assertEqual(d.verify(),10)
    def test_empty(self):self.assertEqual(Dispatcher([],[1,2],lambda t:1).verify(),0)
if __name__=='__main__':unittest.main()
