"""Reconcile scheduler rows and actual CUDA launches conservatively."""
import collections,gzip,json,statistics,sys
from pathlib import Path

def key(r):return r["signature"],r["occurrence"]
def unique(rows,event):
    groups=collections.defaultdict(list)
    for r in rows:
        if r["event"]==event:groups[key(r)].append(r)
    return {k:v[0] for k,v in groups.items() if len(v)==1},sum(len(v) for v in groups.values() if len(v)!=1)
def union(intervals):
    end=None;total=0.
    for a,b in sorted(intervals):
        if b<a:continue
        if end is None or a>end:total+=b-a;end=b
        elif b>end:total+=b-end;end=b
    return total
def exclusive(intervals):
    """Partition active duration; overlap between labels is ambiguous."""
    events=collections.defaultdict(collections.Counter)
    for a,b,label in intervals:
        if b>a:
            events[a][label]+=1;events[b][label]-=1
    active=collections.Counter();prev=None;out=collections.Counter()
    for t,changes in sorted(events.items()):
        labels=[k for k,v in active.items() if v>0]
        if labels and prev is not None:out[labels[0] if len(labels)==1 else "overlap"]+=t-prev
        active.update(changes);prev=t
    return dict(out)
def trace_stats(path,steps):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf8") as f:data=json.load(f)
    events=data["traceEvents"]
    scopes=collections.defaultdict(list);replays=collections.Counter();phase_scopes=collections.Counter()
    for e in events:
        name=e.get("name","")
        if e.get("ph")!="X":continue
        if name.startswith("PHASE14_STEP|"):
            try:_,sig,idx=name.split("|");k=(sig,int(idx))
            except ValueError:continue
            phase=steps[k]["phase"] if k in steps else "unmatched"
            scopes[(e.get("pid"),e.get("tid"))].append((e["ts"],e["ts"]+e["dur"],k,phase))
            phase_scopes[phase]+=1
        elif name.startswith("PHASE14_REPLAY|"):replays[name.split("|")[1]]+=1
    mapping=collections.defaultdict(set);launches=collections.Counter()
    for e in events:
        if e.get("ph")!="X" or not ("cuda_runtime" in e.get("cat","") or "cuda_driver" in e.get("cat","")):continue
        if "launch" not in e.get("name","").lower():continue
        corr=e.get("args",{}).get("correlation")
        if corr is None:continue
        candidates={k for a,b,k,phase in scopes.get((e.get("pid"),e.get("tid")),[]) if a<=e["ts"]<=b}
        if len(candidates)==1:
            k=next(iter(candidates));mapping[corr].add(k)
            launches["graph" if "graphlaunch" in e["name"].lower() else "other"]+=1
    intervals=[];counts=collections.Counter()
    for e in events:
        if e.get("ph")!="X" or "kernel" not in e.get("cat","").split(","):continue
        if "ts" not in e or e.get("dur",0)<=0:continue
        corr=e.get("args",{}).get("correlation");ks=mapping.get(corr,set())
        k=next(iter(ks)) if len(ks)==1 else None
        phase=steps[k]["phase"] if k in steps else "unattributed"
        intervals.append((e["ts"],e["ts"]+e["dur"],phase));counts[phase]+=1
    active=exclusive(intervals);total=sum(active.values())
    return {"file":path.name,"step_annotations":dict(phase_scopes),"replay_wrapper_annotations":dict(replays),
        "attributed_cpu_launches":dict(launches),"kernel_counts":dict(counts),
        "gpu_active_union_us_by_label":active,"gpu_active_union_us":total,
        "certified_phase_active_fraction":sum(active.get(k,0) for k in ("prefill","decode","mixed"))/total if total else None,
        "note":"Only unique CUDA launch correlation inside exact signature+occurrence scope; no imputation from kernel names."}
def report(d):
    rows=[];dropped=0
    for f in sorted(d.glob("diag-*.json")):
        x=json.loads(f.read_text());rows.extend(x["rows"]);dropped+=x["dropped"]
    steps,dup_s=unique(rows,"scheduler_step")
    batches,dup_b=unique(rows,"runner_batch")
    executes,dup_e=unique(rows,"runner_execute")
    timings,dup_t=unique(rows,"scheduler_cpu")
    nonempty={k:r for k,r in steps.items() if r["total"]>0}
    phases=collections.defaultdict(lambda:{"steps":0,"tokens":collections.Counter(),"logical_matched":0,"padded_matched":0,"matched_batches":0,"modes":collections.Counter(),"scheduler_cpu_ns":[]})
    rejected=collections.Counter();coverage=0
    for k,r in nonempty.items():
        phase=r["phase"];v=phases[phase];v["steps"]+=1;v["tokens"].update(r["tokens"])
        b=batches.get(k)
        if b is None or k not in executes:rejected["missing_runner"]+=1
        elif b["logical"]!=r["total"] or b["padded"]<b["logical"]:rejected["count_mismatch"]+=1
        else:
            coverage+=1;v["matched_batches"]+=1;v["logical_matched"]+=b["logical"];v["padded_matched"]+=b["padded"];v["modes"][b["mode"]]+=1
        t=timings.get(k)
        if t:v["scheduler_cpu_ns"].append(t["duration_ns"])
    for phase,v in phases.items():
        t=v.pop("scheduler_cpu_ns");v["instrumented_scheduler_cpu_median_us"]=statistics.median(t)/1000 if t else None
        v["padding_fraction"]=1-v["logical_matched"]/v["padded_matched"] if v["padded_matched"] else None
    traces=[trace_stats(f,nonempty) for f in sorted((d/"trace").rglob("*.json*")) if f.name.endswith((".json",".json.gz"))]
    return {"rows":len(rows),"dropped":dropped,"nonempty_steps":len(nonempty),
        "matched_batches":coverage,"duplicate_event_rows":{"scheduler":dup_s,"runner_batch":dup_b,"runner_execute":dup_e,"scheduler_cpu":dup_t},
        "rejected":dict(rejected),"phase":dict(phases),"peak_kv_usage":max((r["kv_usage"] for r in steps.values()),default=None),
        "preemptions":sum(r["preemptions"] for r in steps.values()),"max_waiting":max((r["waiting"] for r in steps.values()),default=None),
        "traces":traces}
if __name__=="__main__":
    root=Path(sys.argv[1]);result={str(g):report(root/f"run-{g}") for g in (0,1)}
    assert all(result[str(g)]["nonempty_steps"]>0 for g in (0,1)), "no scheduler evidence"
    (root/"phase14-diagnostic.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
