#!/usr/bin/env python3
"""Final full verification: every preset and one match-mode reproduction per
competitor JSON. Saves text tables to report/ and a summary JSON for the
final report."""

import json
import os
import contextlib
import io

from match import (verify_engine_kwargs, load_match_target, format_report)
from presets import PRESETS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report')
os.makedirs(OUT, exist_ok=True)

MATCHES = [
    ("match_white", r'C:\Users\alexa\Downloads\white_noise_analysis.json',
     'for sleep & relaxation'),
    ("match_pink_432", r'C:\Users\alexa\Downloads\pink_noise_analysis.json',
     '432hz boost • 10 hours'),
    ("match_brown_depths", r'C:\Users\alexa\Downloads\brown_noise_analysis.json',
     None),  # resolved by index below
]


def summarize(rep):
    inband = [abs(r['delta']) for r in rep['rows'] if not r['note'] and 50 <= r['center_hz'] <= 8000]
    edge = [abs(r['delta']) for r in rep['rows'] if not r['note'] and not (50 <= r['center_hz'] <= 8000)]
    return {
        'ok': rep['ok'],
        'max_band_delta_50_8k': round(max(inband), 2) if inband else None,
        'max_band_delta_edges': round(max(edge), 2) if edge else None,
        'lufs_delta': round(rep['lufs_delta'], 2) if rep['lufs_delta'] is not None else None,
        'corr_delta': round(rep['corr_delta'], 3) if rep['corr_delta'] is not None else None,
        'slope_delta': round(rep['slope_delta'], 2) if rep['slope_delta'] is not None else None,
        'offset_db': round(rep['offset_db'], 2),
    }


def run(name, kwargs):
    print(f"\n########## {name} ##########", flush=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rep = verify_engine_kwargs(**kwargs)
    text = buf.getvalue()
    # keep only the final attempt's table
    marker = '=== verify'
    final = text[text.rfind(marker):]
    with open(os.path.join(OUT, f'{name}.txt'), 'w', encoding='utf-8') as fh:
        fh.write(final)
    print(final.splitlines()[-1], flush=True)
    return summarize(rep)


summary = {}
for pid in PRESETS:
    summary[f'preset_{pid}'] = run(f'preset_{pid}',
                                   dict(preset=pid, noise_type=pid.split('_')[0]))
for name, path, sub in MATCHES:
    if sub is None:
        d = json.load(open(path, encoding='utf-8'))
        idx = next(i for i, x in enumerate(d) if 'Depths' in x['file'] and '1 hr' in x['file'])
        t = load_match_target(path, index=idx)
    else:
        t = load_match_target(path, substring=sub)
    summary[name] = run(name, dict(match_target=t))

with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as fh:
    json.dump(summary, fh, indent=1)
print('\n' + json.dumps(summary, indent=1), flush=True)
