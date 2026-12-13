"""Common-window completion-credit audit, not physical token generation rate.
Records: execution_id, corpus_id, gpu, admitted, completed, completion_tokens,
finish_reason, valid. Complete ledger of admissions is required independently.
Repeated corpus IDs are allowed ONLY in saturation screening.
"""
import math


def audit(records, admitted_ids, start, end, block_seconds=20, gpus=(0, 1)):
    if not all(math.isfinite(x) for x in (start, end, block_seconds)) or end <= start or block_seconds <= 0:
        raise ValueError('invalid window')
    gpus = tuple(gpus)
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('invalid GPU set')
    expected = list(admitted_ids)
    if len(set(expected)) != len(expected):
        raise ValueError('duplicate ledger ID')
    seen = set()
    for r in records:
        k = r['execution_id']
        if k in seen:
            raise ValueError('duplicate final ID')
        seen.add(k)
        if r['gpu'] not in gpus or not r['corpus_id']:
            raise ValueError('invalid GPU/corpus ID')
        a, b = r['admitted'], r['completed']
        if not all(math.isfinite(x) for x in (a, b)) or b < a:
            raise ValueError('invalid timestamps')
        n = r['completion_tokens']
        if type(n) is not int or n < 0:
            raise ValueError('invalid token count')
    if seen != set(expected):
        raise ValueError('admission/final ledger mismatch')
    good = lambda r: r['valid'] is True and r['finish_reason'] == 'stop' and r['completion_tokens'] > 0
    def metrics(lo, hi, gpu):
        rows = [r for r in records if r['gpu'] == gpu and lo <= r['completed'] < hi]
        valid = [r for r in rows if good(r)]
        tokens = sum(r['completion_tokens'] for r in valid)
        return {'valid': len(valid), 'invalid': len(rows)-len(valid), 'tokens': tokens,
                'tokens_s': tokens/(hi-lo), 'sentences_s': len(valid)/(hi-lo),
                'carry_in': sum(r['admitted'] < lo for r in valid),
                'overrun': sum(r['gpu'] == gpu and lo <= r['admitted'] < hi <= r['completed'] for r in records),
                'unique_corpus_ids': len({r['corpus_id'] for r in valid})}
    per_gpu = {str(g): metrics(start, end, g) for g in gpus}
    blocks = []
    lo = start
    while lo < end:
        hi = min(lo + block_seconds, end)
        if hi <= lo:
            raise ValueError('block cannot advance clock')
        blocks.append({'start': lo, 'end': hi, 'per_gpu': {str(g): metrics(lo, hi, g) for g in gpus}})
        lo = hi
    invalid = sum(not good(r) for r in records)
    return {'start': start, 'end': end, 'per_gpu': per_gpu, 'blocks': blocks,
            'total_ledger_invalid': invalid, 'complete_valid_ledger': invalid == 0,
            'note': 'Completion-credit rate; repeated corpus screening is not unique production throughput.'}
