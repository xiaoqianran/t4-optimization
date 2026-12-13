"""Opt-in Phase 14 diagnostic; no native source edits."""
import os,inspect,functools,atexit,json
from pathlib import Path
from .phase_observer import Sink,install_scheduler,install_runner
_registered=False
def register():
    global _registered
    if _registered:return
    import torch,vllm
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.forward_context import get_forward_context,is_forward_context_available
    assert vllm.__version__=="0.34.0",vllm.__version__
    assert list(inspect.signature(Scheduler._update_after_schedule).parameters)==["self","scheduler_output"]
    assert list(inspect.signature(GPUModelRunner.prepare_inputs).parameters)==["self","scheduler_output","batch_req_state","batch_desc","num_active_loras"]
    d=Path(os.environ["PHASE14_DIAG_DIR"]); flag=d/"diag.active"
    class DiagnosticSink(Sink):
        def __init__(self):
            super().__init__(str(d/f"diag-{os.getpid()}.json"),max_rows=20000)
            self.active=False
        def enabled(self):
            active=flag.exists()
            if self.active and not active:self.flush()
            self.active=active
            return active
        def emit(self,row):
            super().emit(row)
            if len(self.rows)%32==0 and not self.dropped:self.flush()
        def flush(self):
            p=Path(self.path);tmp=p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"rows":self.rows,"dropped":self.dropped}))
            tmp.replace(p)
    sink=DiagnosticSink()
    atexit.register(sink.flush)
    install_scheduler(Scheduler,sink,sink.enabled)
    install_runner(GPUModelRunner,sink,torch.profiler.record_function,sink.enabled)
    original=CUDAGraphWrapper.__call__
    source=inspect.getsource(original)
    assert all(x in source for x in ("entry.cudagraph.replay()", "self.concrete_cudagraph_entries","forward_context.batch_descriptor")), "graph replay contract differs"
    @functools.wraps(original)
    def traced(self,*args,**kwargs):
        if not sink.enabled() or not is_forward_context_available():
            return original(self,*args,**kwargs)
        ctx=get_forward_context();desc=ctx.batch_descriptor
        if desc is None or ctx.cudagraph_runtime_mode!=self.runtime_mode:
            return original(self,*args,**kwargs)
        entry=self.concrete_cudagraph_entries.get(desc)
        if entry is None or entry.cudagraph is None:
            return original(self,*args,**kwargs)
        with torch.profiler.record_function(f"PHASE14_REPLAY|{ctx.cudagraph_runtime_mode.name}|{desc.num_tokens}"):
            return original(self,*args,**kwargs)
    CUDAGraphWrapper.__call__=traced
    _registered=True
    print("PHASE14_DIAG_REGISTERED",os.getpid(),flush=True)
