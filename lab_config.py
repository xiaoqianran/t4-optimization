TRACKS=("compute","memory","quant","attention","compiler","execution")
CPU=1
MEM_MIB=2048
TIMEOUT=105
STARTUP=35
TAIL=5
MAX_CONTAINERS=6
RATE=.000150+CPU*.0000131+MEM_MIB/1024*.00000222

def estimate_cost(count=6, seconds=TIMEOUT+STARTUP+TAIL):
    if not 1<=count<=MAX_CONTAINERS or seconds<0: raise ValueError("invalid bounds")
    return count*seconds*RATE

def validate_plan(budget=0.0,tracks=TRACKS):
    if not tracks or len(set(tracks))!=len(tracks) or not set(tracks)<=set(TRACKS):
        raise ValueError("invalid tracks")
    if budget<0: raise ValueError("budget must be zero (uncapped) or positive")
    estimate=estimate_cost(len(tracks))
    if budget>0 and estimate>budget: raise ValueError("estimated expense exceeds budget ceiling")
    return estimate
