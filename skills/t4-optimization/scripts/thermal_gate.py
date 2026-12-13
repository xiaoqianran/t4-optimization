"""Screen within-period warmup stability from real telemetry, not GPU speed.

Input: JSON list of Phase 16 telemetry sample dicts (t, index, utilization.gpu,
clocks.sm, temperature.gpu). Times use the same monotonic clock. Thresholds are
proposed screening defaults; they do not prove thermal equivalence across arms.
"""
import argparse
import json
import math
import statistics
from pathlib import Path


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def screen(samples, gpu, end=None, window=10.0, min_samples=10,
           active_fraction=0.8, clock_delta=0.03, temp_delta=1.0, max_gap=2.0):
    if window <= 0 or min_samples < 2 or max_gap <= 0:
        raise ValueError('invalid window/sample/gap configuration')
    rows = sorted((r for r in samples if r.get('index') == gpu and finite(r.get('t'))),
                  key=lambda r: r['t'])
    if end is None:
        if not rows:
            return {'stable': False, 'reason': 'no samples', 'gpu': gpu}
        end = rows[-1]['t']
    if not finite(end):
        raise ValueError('invalid end timestamp')
    windows = []
    for i in (2, 1):
        lo, hi = end-i*window, end-(i-1)*window
        part = [r for r in rows if lo < r['t'] <= hi]
        ts = [r['t'] for r in part]
        fields = ('utilization.gpu', 'clocks.sm', 'temperature.gpu')
        valid = all(all(finite(r.get(k)) for k in fields)
                    and 0 <= r['utilization.gpu'] <= 100
                    and r['clocks.sm'] > 0 for r in part)
        coverage = len(ts) >= min_samples and len(ts) == len(set(ts))
        if coverage:
            coverage = max(b-a for a, b in zip([lo]+ts, ts+[hi])) <= max_gap
        active = [r for r in part if valid and r['utilization.gpu'] >= 80]
        fraction = len(active)/len(part) if part else 0.0
        ok = valid and coverage and fraction >= active_fraction and bool(active)
        windows.append({'start': lo, 'end': hi, 'samples': len(part),
                        'active_fraction': fraction, 'valid_fields': valid,
                        'coverage_ok': coverage, 'ok': ok,
                        'median_active_clock_mhz': statistics.median(r['clocks.sm'] for r in active) if active else None,
                        'median_temperature_c': statistics.median(r['temperature.gpu'] for r in part) if valid and part else None})
    out = {'gpu': gpu, 'stable': False, 'windows': windows,
           'note': 'Within-period warmup screen only, not proof of A/B equivalence or causal GPU frequency effects.'}
    if not all(w['ok'] for w in windows):
        return dict(out, reason='insufficient coverage, fields, or active samples')
    a, b = windows
    dc = abs(b['median_active_clock_mhz']/a['median_active_clock_mhz']-1)
    dt = abs(b['median_temperature_c']-a['median_temperature_c'])
    stable = dc <= clock_delta and dt <= temp_delta
    return dict(out, stable=stable, clock_relative_change=dc, temperature_change_c=dt,
                reason='within thresholds' if stable else 'within-period drift')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('samples', type=Path)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--end', type=float)
    a = p.parse_args()
    result = screen(json.loads(a.samples.read_text()), a.gpu, end=a.end)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['stable'] else 1)
