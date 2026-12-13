"""Pure Python scheduling primitives: no GPU or model dependencies."""
from collections import deque
from math import isfinite
from threading import Lock

def _check(tasks, rates, cost):
    if not rates or any(not isfinite(x) or x <= 0 for x in rates):raise ValueError('positive finite rates required')
    ids=[t['id'] for t in tasks]
    if len(set(ids))!=len(ids):raise ValueError('duplicate task IDs')
    if any(not isfinite(cost(t)) or cost(t)<=0 for t in tasks):raise ValueError('positive finite costs required')

def weighted_partition(tasks,rates,cost):
    """Greedy longest estimated task first; choose minimum projected finish time."""
    tasks=list(tasks);rates=list(rates);_check(tasks,rates,cost)
    groups=[[] for _ in rates];loads=[0.0]*len(rates)
    for t in sorted(tasks,key=cost,reverse=True):
        n=min(range(len(rates)),key=lambda i:(loads[i]+cost(t))/rates[i])
        groups[n].append(t);loads[n]+=cost(t)
    return groups

class Dispatcher:
    """Thread-safe work-conserving queue with one inflight chunk per GPU.
    Caller must abort a measured run on worker failure; no implicit retries.
    Rates are estimated-work units/s, measured from actual completed chunk cost.
    """
    def __init__(self,tasks,rates,cost,*,minimum=256,maximum=768,target_seconds=3.,alpha=.3):
        tasks=list(tasks);rates=list(rates);_check(tasks,rates,cost)
        if not 1<=minimum<=maximum or not 0<alpha<=1 or target_seconds<=0:raise ValueError('invalid chunk configuration')
        self.pending=deque(tasks);self.rates=rates;self.cost=cost;self.minimum=minimum;self.maximum=maximum;self.target_seconds=target_seconds;self.alpha=alpha
        self.inflight={};self.done=set();self.total=len(tasks);self.lock=Lock()
    def claim(self,gpu):
        with self.lock:
            if gpu not in range(len(self.rates)) or gpu in self.inflight:raise ValueError('invalid GPU or already inflight')
            if not self.pending:return []
            limit=self.rates[gpu]*self.target_seconds;work=0.;chunk=[]
            while self.pending and len(chunk)<self.maximum:
                t=self.pending[0];c=self.cost(t)
                if len(chunk)>=self.minimum and work+c>limit:break
                chunk.append(self.pending.popleft());work+=c
            self.inflight[gpu]=chunk
            return list(chunk)
    def complete(self,gpu,ids,seconds):
        with self.lock:
            chunk=self.inflight.get(gpu);ids=list(ids)
            if chunk is None or not isfinite(seconds) or seconds<=0:raise ValueError('invalid completion')
            expected={t['id'] for t in chunk}
            if len(ids)!=len(expected) or set(ids)!=expected or self.done.intersection(ids):raise ValueError('missing/duplicate/unexpected completion')
            observed=sum(self.cost(t) for t in chunk)/seconds;old=self.rates[gpu]
            self.rates[gpu]=(1-self.alpha)*old+self.alpha*min(2*old,max(.5*old,observed))
            self.done.update(ids);del self.inflight[gpu]
    def verify(self):
        with self.lock:
            if self.pending or self.inflight or len(self.done)!=self.total:raise ValueError('incomplete run')
            return len(self.done)
