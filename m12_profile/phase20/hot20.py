"""Phase20: continuous common-clock windows, no drain inside a period."""
import asyncio, gzip, hashlib, json, os, signal, statistics as st, sys, threading, time
from collections import defaultdict
from pathlib import Path
from queue19 import run
from metrics19 import metrics, spread, cv, candidate, quality_gate
from phase8.telemetry import collect, summarize

WARM=120
SCREEN=120
HOLD=300
EXPECTED={"dev":"cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435","devtest":"a330dbdeedd9d592d1db02c2a74a6dad5f52726502b43834c331cab22d0c34dd","quality":"dc7c868fa70ad344a9f302bdaedb1b8f9d676571906a5ce185039ccecc7648f3","warm0":"0691fdc516748af1014abc8570e4c9986eedf60f22face0555e32e316ebe4098","warm1":"6fe84a356ed38418c03a3147fb527a1830c4df1c206452c63942e283cbaa2b15"}

def digest(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def dumpgz(p,obj):
    with gzip.open(p,'wt',encoding='utf-8',compresslevel=5) as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'))

def partition(records,lo,hi):
    inside=[r for r in records if lo<=r['completed']<hi]
    admitted=[r for r in records if lo<=r['admitted']<hi]
    carry=[r for r in inside if r['admitted']<lo]
    over=[r for r in admitted if r['completed']>=hi]
    assert len(inside)==len(admitted)+len(carry)-len(over)
    return inside,dict(carry_in=len(carry),carry_out=len(over),carry_in_tokens=sum(r['completion_tokens'] for r in carry),carry_out_tokens=sum(r['completion_tokens'] for r in over),admitted=len(admitted))

def window(records,samples,start,lo,hi,errors,lengths):
    r,b=partition(records,lo,hi);sec=hi-lo
    m=metrics(r,sec);m.update(b);m['lo']=lo;m['hi']=hi
    m['gpu']={str(g):metrics([x for x in r if x['gpu']==g],sec) for g in (0,1)}
    m['telemetry']={str(g):summarize(samples,start+lo,start+hi,g) for g in (0,1)}
    m['input_tokens_s']=sum(lengths[x['id']] for x in r)/sec
    m['bins']=[]
    for l in range(lo,hi,20):
        h=min(hi,l+20);rr,_=partition(records,l,h)
        m['bins'].append(dict(lo=l,hi=h,**metrics(rr,h-l)))
    valid=not errors;flags=[]
    for g in (0,1):
        rs=[x for x in samples if x['index']==g and start+lo<=x['t']<start+hi]
        ts=[x['t'] for x in rs];t=m['telemetry'][str(g)]
        valid &= len(rs)>=sec//2 and max(y-x for x,y in zip([start+lo]+ts,ts+[start+hi]))<=2
        valid &= t['active_samples']>=.8*len(rs) and bool(rs)
        valid &= all(isinstance(x.get('power.draw'),(int,float)) and x['power.draw']>0 for x in rs)
        valid &= bool(t['decoded_mask_fractions'])
        for reason in ('hw_thermal_slowdown','sw_thermal_slowdown','hw_power_brake_slowdown'):
            if t['decoded_mask_fractions'].get(reason,0)>0 or any(k.endswith('.'+reason) and v['active']>0 for k,v in t['active_reason_flags'].items()):flags.append((g,reason))
    energy=sum(t['estimated_energy_j'] or 0 for t in m['telemetry'].values())
    m['energy_eff']=m['tokens']/energy if energy else 0
    m['thermal_flags']=flags;m['telemetry_errors']=errors
    m['boundary_token_fraction']=abs(m['carry_in_tokens']-m['carry_out_tokens'])/m['tokens']
    m['qualified']=bool(valid and not flags and energy and spread([x['tps'] for x in m['bins']])<=.05 and m['boundary_token_fraction']<=.02)
    return m

def stable(a,b):
    return a['qualified'] and b['qualified'] and all(spread([a[k],b[k]])<=.02 for k in ('tps','sps'))

def compact_records(records):
    return [{k:v for k,v in r.items() if k not in ('reference','src','dst')} for r in records]
