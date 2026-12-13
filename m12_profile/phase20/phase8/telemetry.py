"""Read-only NVIDIA telemetry. Unsupported fields are null, not zero."""
import csv, subprocess, time, statistics
BASE=["index","utilization.gpu","utilization.memory","memory.used","temperature.gpu","clocks.sm","clocks.mem","power.draw","power.limit","pstate"]
REASONS=["gpu_idle","applications_clocks_setting","sw_power_cap","hw_slowdown","hw_thermal_slowdown","hw_power_brake_slowdown","sw_thermal_slowdown","sync_boost"]
def command(fields,env):
    p=subprocess.run(["nvidia-smi","--query-gpu="+",".join(fields),"--format=csv,noheader,nounits"],env=env,capture_output=True,text=True,timeout=4)
    if p.returncode:raise RuntimeError(p.stderr or p.stdout)
    return list(csv.reader(p.stdout.splitlines(),skipinitialspace=True))
def parse(s):
    s=s.strip()
    if s.lower() in ("active","not active"):return s.lower()=="active"
    if s.startswith("0x"):
        try:return int(s,16)
        except ValueError:return None
    try:return float(s)
    except ValueError:return s if s.startswith("P") and s[1:].isdigit() else None
def discover(env):
    fields=BASE[:];command(fields,env)
    for prefix in ("clocks_event_reasons","clocks_throttle_reasons"):
        found=[]
        for key in ["active","supported"]+REASONS:
            candidate=prefix+"."+key
            try:command([candidate],env);found.append(candidate)
            except (RuntimeError,subprocess.TimeoutExpired):pass
        if found:
            fields+=found;break
    # Newer driver may expose elapsed clock-event counters.
    for key in ("sw_power_capping","sw_thermal_slowdown","hw_thermal_slowdown","hw_power_braking","sync_boost"):
        candidate="clocks_event_reasons_counters."+key
        try:command([candidate],env);fields.append(candidate)
        except (RuntimeError,subprocess.TimeoutExpired):pass
    return fields
def collect(fields,env):
    t=time.monotonic()
    data=command(fields,env)
    return [dict(t=t,**{k:parse(v) for k,v in zip(fields,row)}) for row in data if len(row)==len(fields)]
def summarize(samples,start,end,gpu):
    # Window includes only measured activity; no unsupported field is silently assumed inactive.
    rows=[x for x in samples if x["index"]==gpu and start<=x["t"]<end]
    active=[r for r in rows if isinstance(r.get("utilization.gpu"),(int,float)) and r["utilization.gpu"]>=80]
    out={"samples":len(rows),"active_samples":len(active)}
    for field in BASE[1:]:
        values=[r[field] for r in rows if isinstance(r.get(field),(int,float)) and not isinstance(r[field],bool)]
        av=[r[field] for r in active if isinstance(r.get(field),(int,float)) and not isinstance(r[field],bool)]
        if values:out[field]={"mean":statistics.mean(values),"peak":max(values),"min":min(values),"active_mean":statistics.mean(av) if av else None}
    flags={}
    for key in set().union(*(r.keys() for r in rows)) if rows else []:
        if "reason" not in key:continue
        vals=[r[key] for r in active if isinstance(r.get(key),bool)]
        if vals:flags[key]={"active":sum(vals),"observed":len(vals),"fraction":sum(vals)/len(vals)}
    out["active_reason_flags"]=flags
    out["active_masks"]={str(v):sum(r.get("clocks_event_reasons.active",r.get("clocks_throttle_reasons.active"))==v for r in active) for v in set(r.get("clocks_event_reasons.active",r.get("clocks_throttle_reasons.active")) for r in active) if v is not None}
    masks=[r.get("clocks_event_reasons.active",r.get("clocks_throttle_reasons.active")) for r in active]
    masks=[v for v in masks if isinstance(v,int) and not isinstance(v,bool)]
    bits={"gpu_idle":1,"applications_clocks_setting":2,"sw_power_cap":4,"hw_slowdown":8,"sync_boost":16,"sw_thermal_slowdown":32,"hw_thermal_slowdown":64,"hw_power_brake_slowdown":128,"display_clock_setting":256}
    out["decoded_mask_fractions"]={name:sum(bool(v&bit) for v in masks)/len(masks) for name,bit in bits.items()} if masks else {}
    out["clock_counter_deltas"]={}
    for key in set().union(*(r.keys() for r in rows)) if rows else []:
        if "reasons_counters" not in key:continue
        v=[r[key] for r in rows if isinstance(r.get(key),(float,int)) and not isinstance(r[key],bool)]
        if len(v)>1 and v[-1]>=v[0]:out["clock_counter_deltas"][key]=v[-1]-v[0]
    p=[r["power.draw"] for r in rows if isinstance(r.get("power.draw"),(int,float))]
    out["estimated_energy_j"]=statistics.mean(p)*(end-start) if p else None
    return out
if __name__=="__main__":
    assert parse("Active") is True and parse("Not Active") is False and parse("N/A") is None and parse("0x00000004")==4
    s=[{"index":0,"t":1,"utilization.gpu":95,"power.draw":65,"clocks_event_reasons.sw_power_cap":True},{"index":0,"t":2,"utilization.gpu":0,"power.draw":10,"clocks_event_reasons.sw_power_cap":False}]
    a=summarize(s,0,3,0);assert a["active_reason_flags"]["clocks_event_reasons.sw_power_cap"]["fraction"]==1 and a["active_samples"]==1
    print("PASS telemetry parse, unsupported and active-only reason aggregation")
