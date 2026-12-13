"""Validate paired scheduling runs and report screening, not statistical proof.
Input: JSON {"runs": [...]} with strategy, rep, tps, sentences_s, valid,
requests, chrf and per-GPU data, as recorded by the Phase 6 notebook.
"""
import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(runs, baseline="equal", gain_gate=.02, quality_gate=.3):
    if not runs:
        raise ValueError("no runs")
    if any(not math.isfinite(g) or g < 0 for g in (gain_gate, quality_gate)):
        raise ValueError("gates must be finite and nonnegative")
    by = {}
    for row in runs:
        name, rep = row["strategy"], row["rep"]
        if rep in by.setdefault(name, {}):
            raise ValueError("duplicate strategy/repetition")
        for key in ("tps", "sentences_s", "chrf"):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"invalid {key}")
        if row["tps"] <= 0 or row["sentences_s"] <= 0:
            raise ValueError("nonpositive throughput")
        if any(type(row[k]) is not int for k in ("requests", "valid")) or row["requests"] <= 0 or not 0 <= row["valid"] <= row["requests"]:
            raise ValueError("invalid request counts")
        by[name][rep] = row
    if baseline not in by:
        raise ValueError("missing baseline")
    base = by[baseline]
    result = {}
    for name, group in by.items():
        if group.keys() != base.keys():
            raise ValueError("unpaired repetitions")
        ms = [group[k] for k in sorted(group)]
        bs = [base[k] for k in sorted(group)]
        if any(m["requests"] != b["requests"] for m, b in zip(ms, bs)):
            raise ValueError("unmatched workload sizes")
        gains = [m["tps"] / b["tps"] - 1 for m, b in zip(ms, bs)]
        sentence_gains = [m["sentences_s"] / b["sentences_s"] - 1 for m,b in zip(ms,bs)]
        quality = [m["chrf"] - b["chrf"] for m,b in zip(ms,bs)]
        valid = all(m["valid"] == m["requests"] for m in ms+bs)
        tps = [m["tps"] for m in ms]
        mean = statistics.mean(tps)
        result[name] = dict(mean_tps=mean, mean_sentences_s=statistics.mean(m["sentences_s"] for m in ms),
                            cv=statistics.pstdev(tps)/mean, paired_tps_gain=gains,
                            paired_sentence_gain=sentence_gains, paired_chrf_delta=quality,
                            successful=sum(m["valid"] for m in ms), requests=sum(m["requests"] for m in ms),
                            passes_screen=valid and len(ms)>=2 and min(gains)>=gain_gate and min(sentence_gains)>=gain_gate and min(quality)>=-quality_gate)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--baseline", default="equal")
    p.add_argument("--gain-gate", type=float, default=.02)
    p.add_argument("--quality-gate", type=float, default=.3)
    a=p.parse_args()
    data=json.loads(a.input.read_text())
    print(json.dumps(summarize(data["runs"],a.baseline,a.gain_gate,a.quality_gate),indent=2))


if __name__=="__main__":
    main()
