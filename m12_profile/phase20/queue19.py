"""Global work-conserving queue; no disk I/O in measured request path."""
import asyncio, time
from collections import deque

async def run(paths,rows,window=384,seconds=None,repeat=False,shards=None):
    assert window>0 and rows and len({r['id'] for r in rows})==len(rows)
    assert not repeat or seconds is not None
    q=deque(rows); qs=[deque(s) for s in shards] if shards is not None else None
    assert qs is None or (not repeat and sorted(r['id'] for s in qs for r in s)==sorted(r['id'] for r in rows))
    start=time.monotonic();end=start+seconds if seconds is not None else float('inf')
    assigned={}; finals={}; seq=0; cycles=0; high=[0,0]
    async def card(g):
        nonlocal seq,cycles
        rd,wr=await asyncio.open_unix_connection(paths[g],limit=2**20)
        pending={}; queue=qs[g] if qs is not None else q
        def take():
            nonlocal seq,cycles
            if time.monotonic()>=end:return False
            if not queue and repeat:
                queue.extend(rows);cycles+=1
            if not queue:return False
            r=queue.popleft();eid=f'g{g}-{seq}';seq+=1
            a={'execution_id':eid,'id':r['id'],'gpu':g,'admitted':time.monotonic()-start,'cycle':cycles}
            assigned[eid]=a;pending[eid]=a;high[g]=max(high[g],len(pending))
            import json
            wr.write((json.dumps(dict(r,execution_id=eid),ensure_ascii=False,separators=(',',':'))+'\n').encode())
            return True
        try:
            for _ in range(window):
                if not take():break
            await wr.drain()
            while pending:
                line=await rd.readline();now=time.monotonic()-start
                if not line:raise RuntimeError('worker disconnected')
                import json
                obj=json.loads(line)
                if 'error' in obj:raise RuntimeError(obj['error'])
                r=obj['record'];eid=r['execution_id'];a=pending.pop(eid)
                assert r['id']==a['id'] and eid not in finals
                assert r['completion_tokens']==len(r['token_ids']) and r['completion_tokens']>0 and r['translation'] and r['finish_reason']=='stop' and r['valid']
                finals[eid]={**r,**a,'completed':now}
                take();await wr.drain()
        finally:
            wr.close();await wr.wait_closed()
    tasks=[asyncio.create_task(card(g)) for g in range(2)]
    try:await asyncio.wait_for(asyncio.gather(*tasks),(seconds or 60)+60)
    finally:
        for t in tasks:
            if not t.done():t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
    elapsed=time.monotonic()-start
    assert set(assigned)==set(finals)
    if not repeat:assert len({a['id'] for a in assigned.values()})==len(assigned)
    if seconds is None:assert len(finals)==len(rows)
    elif elapsed<seconds:raise RuntimeError('corpus exhausted before deadline')
    duration=seconds if seconds is not None else elapsed
    rec=list(finals.values());timed=[r for r in rec if r['completed']<duration] if seconds is not None else rec
    assert timed
    return {'start':start,'seconds':duration,'elapsed':elapsed,'records':rec,'admissions':list(assigned.values()),'max_pending':high,'late':len(rec)-len(timed),'cycles':cycles,'timed':timed}
