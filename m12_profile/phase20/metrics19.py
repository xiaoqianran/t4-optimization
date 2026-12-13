"""Pre-registered gates. Periods are experimental units, not 10s bins."""
import statistics as st
from collections import defaultdict

def cv(x):return st.pstdev(x)/st.mean(x) if len(x)>1 and min(x)>0 else float('inf')
def spread(x):return (max(x)-min(x))/st.mean(x) if min(x)>0 else float('inf')
def quantile(xs,p):
    a=sorted(xs);return a[min(len(a)-1,max(0,int(p*len(a)+.999999)-1))]
def metrics(records,seconds):
    assert records and seconds>0
    n=len(records);tokens=sum(r['completion_tokens'] for r in records)
    lat=[r['completed']-r['admitted'] for r in records]
    return dict(n=n,tokens=tokens,tps=tokens/seconds,sps=n/seconds,mean_output=tokens/n,
                p50=quantile(lat,.5),p95=quantile(lat,.95),unique=len({r['id'] for r in records}))
def quality_gate(a,b):
    return set(a)==set(b) and bool(a) and all(b[k]['chrf']>=a[k]['chrf']-.3 for k in a)
def baseline(a,b):
    reasons=[]
    for k in ('tps','sps'):
        if spread([a[k],b[k]])>.02:reasons.append(k+' repeatability')
    if abs(st.mean([a['tps'],b['tps']])/5800.07-1)>.03:reasons.append('historical mismatch')
    if not all(x['qualified'] for x in (a,b)):reasons.append('period quality/telemetry/stability')
    if not (quality_gate(a['quality'],b['quality']) and quality_gate(b['quality'],a['quality'])):reasons.append('paired quality repeatability')
    return reasons
def candidate(a,b,c,d):
    # ABBA: pair A1-B1 and A2-B2. No fake 95% CI from two periods.
    pairs=[(a,b),(d,c)];reasons=[];gains=[]
    if spread([a['tps'],d['tps']])>.02 or spread([a['sps'],d['sps']])>.02:reasons.append('A drift across crossover')
    if spread([b['tps'],c['tps']])>.02 or spread([b['sps'],c['sps']])>.02:reasons.append('B repeatability')
    for x,y in pairs:
        gains.append(y['tps']/x['tps']-1)
        if not x['qualified'] or not y['qualified']:reasons.append('invalid period')
        if y['tps']<1.02*x['tps'] or y['sps']<1.02*x['sps']:reasons.append('paired throughput <2%')
        if y['energy_eff']<.98*x['energy_eff']:reasons.append('energy')
        if any(y['quality_latency'][k]>1.05*x['quality_latency'][k] for k in ('p50','p95')):reasons.append('paired fixed-ID latency')
        if not quality_gate(x['quality'],y['quality']):reasons.append('paired direction chrF++')
        if any(y['gpu'][g]['tps']<.98*x['gpu'][g]['tps'] for g in ('0','1')):reasons.append('per GPU regression')
    return dict(reasons=reasons,gains=gains,eligible=not reasons,statistical_status='two paired periods; engineering screen, not 95% confidence proof')
