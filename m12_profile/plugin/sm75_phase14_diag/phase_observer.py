"""Phase14 read-only diagnostic helpers. No model/torch dependency for fixtures."""
from collections import Counter
from dataclasses import dataclass
from functools import wraps
import hashlib
import json
import os
import time

@dataclass(frozen=True)
class Progress:
    prompt: int
    computed: int
    generated: int = 0
    special: bool = False

def classify(scheduled, progress, total):
    if any(type(v) is not int or v < 0 for v in scheduled.values()) or sum(scheduled.values()) != total:
        raise ValueError("scheduler token counters do not reconcile")
    counts = Counter(prefill=0, decode=0, unknown=0)
    reqs = Counter(prefill=0, decode=0, unknown=0)
    for rid, size in scheduled.items():
        if not size:
            continue
        p = progress.get(rid)
        if (p is None or p.special or min(p.prompt,p.computed,p.generated)<0
                or (p.generated>0 and p.computed<p.prompt+p.generated-1)
                or (p.computed>p.prompt+p.generated)):
            counts["unknown"] += size
            reqs["unknown"] += 1
            continue
        pre = min(size,max(0,p.prompt-p.computed))
        dec = size-pre
        # Baseline is non-speculative decoder-only text. More than one
        # decode input per request is not certified as ordinary decode.
        if dec>1 or (dec and (p.generated==0 or p.computed+size>p.prompt+p.generated)):
            counts["unknown"] += size
            reqs["unknown"] += 1
            continue
        counts["prefill"] += pre
        counts["decode"] += dec
        reqs["prefill"] += bool(pre)
        reqs["decode"] += bool(dec)
    phase=("unknown" if counts["unknown"] else "mixed" if counts["prefill"] and counts["decode"]
           else "prefill" if counts["prefill"] else "decode" if counts["decode"] else "empty")
    assert sum(counts.values())==total
    return {"phase":phase,"tokens":dict(counts),"requests":dict(reqs),"total":total}

def signature(scheduled):
    raw=json.dumps(sorted(scheduled.items()),separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()

def snapshot(scheduler, output):
    # Hook BEFORE _update_after_schedule advances num_computed_tokens.
    # The scheduler already accounted for cached prompt progress here.
    progress={}
    special=set(output.scheduled_spec_decode_tokens)|set(output.scheduled_encoder_inputs)
    # Resumed requests may prefill generated history, not ordinary decode.
    special.update(r.req_id for r in output.scheduled_new_reqs
                   if len(r.prefill_token_ids)>r.prompt_len or r.replay_start)
    preempted=set(output.preempted_req_ids or ())
    for rid in output.num_scheduled_tokens:
        r=scheduler.requests.get(rid)
        if r is not None:
            progress[rid]=Progress(r.num_prompt_tokens,r.num_computed_tokens,
                r.num_output_tokens+r.num_output_placeholders,
                rid in special or rid in preempted)
    result=classify(output.num_scheduled_tokens,progress,output.total_num_scheduled_tokens)
    run,wait=scheduler.get_request_counts()
    return dict(result,signature=signature(output.num_scheduled_tokens),
        running=run,waiting=wait,kv_usage=float(scheduler.kv_cache_manager.usage),
        preemptions=len(preempted))

def padding(logical, physical, mode):
    if not (type(logical) is int and type(physical) is int and 0<logical<=physical):
        raise ValueError("invalid logical/physical token counts")
    return dict(logical=logical,padded=physical,padding=physical-logical,mode=str(mode))

class Sink:
    def __init__(self,path,max_rows=4096):
        self.path=path
        self.max_rows=max_rows
        self.rows=[]
        self.dropped=0
        self.ordinals=Counter()
    def emit(self,row):
        if len(self.rows)>=self.max_rows:
            self.dropped+=1
            return
        if "signature" in row:
            key=(row["event"],row["signature"])
            self.ordinals[key]+=1
            row=dict(row,occurrence=self.ordinals[key])
        self.rows.append(dict(row,pid=os.getpid(),mono_ns=time.monotonic_ns()))
    def flush(self):
        # Explicitly called outside measurement or via worker exit.
        with open(self.path,"w",encoding="utf8") as f:
            json.dump({"rows":self.rows,"dropped":self.dropped},f)

def install_scheduler(cls,sink,enabled=lambda:True):
    original=cls._update_after_schedule
    schedule=cls.schedule
    @wraps(original)
    def before(self,out,*args,**kwargs):
        if enabled():sink.emit(dict(snapshot(self,out),event="scheduler_step"))
        return original(self,out,*args,**kwargs)
    @wraps(schedule)
    def timed(self,*args,**kwargs):
        if not enabled():return schedule(self,*args,**kwargs)
        t=time.monotonic_ns()
        out=schedule(self,*args,**kwargs)
        sink.emit(dict(event="scheduler_cpu",signature=signature(out.num_scheduled_tokens),
            duration_ns=time.monotonic_ns()-t))
        return out
    cls._update_after_schedule=before
    cls.schedule=timed

def install_runner(cls,sink,annotation=None,enabled=lambda:True):
    original=cls.prepare_inputs
    execute=cls.execute_model
    @wraps(original)
    def prepare(self,scheduler_output,batch_req_state,batch_desc,num_active_loras):
        out=original(self,scheduler_output,batch_req_state,batch_desc,num_active_loras)
        if enabled():
            sink.emit(dict(event="runner_batch",signature=signature(scheduler_output.num_scheduled_tokens),
                **padding(int(out.num_tokens),int(out.num_tokens_after_padding),batch_desc.cg_mode)))
        return out
    @wraps(execute)
    def run(self,scheduler_output,*args,**kwargs):
        # Exclude dummy/capture/warmup calls. The pinned signature has
        # intermediate_tensors first, dummy_run second, after scheduler_output.
        dummy=kwargs.get("dummy_run",args[1] if len(args)>1 else False)
        if dummy or not scheduler_output.total_num_scheduled_tokens or not enabled():
            return execute(self,scheduler_output,*args,**kwargs)
        sig=signature(scheduler_output.num_scheduled_tokens)
        sink.emit(dict(event="runner_execute",signature=sig))
        idx=sink.ordinals[("runner_execute",sig)]
        if annotation is None or len(sink.rows)>=sink.max_rows:
            return execute(self,scheduler_output,*args,**kwargs)
        with annotation(f"PHASE14_STEP|{sig}|{idx}"):
            return execute(self,scheduler_output,*args,**kwargs)
    cls.prepare_inputs=prepare
    cls.execute_model=run
