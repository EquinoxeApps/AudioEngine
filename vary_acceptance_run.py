import contextlib
import io
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from variation import sample_variation, predict_fitted_slope
from mine_presets import band_rms_db
from match import verify_engine_kwargs
from envelopes import FAMILY_ENVELOPES

VARY = 0.5
PRESETS = ['white_dark', 'pink_classic_deep', 'brown_standard']
MIN_PAIR_RMS = 1.3  # margin over the 1.0 dB same-master threshold


def pick_seeds(pid):
    chosen = []
    for s in range(1, 500):
        bands = sample_variation(pid, s, VARY)[4]
        if all(band_rms_db(bands, sample_variation(pid, c, VARY)[4]) >= MIN_PAIR_RMS
               for c in chosen):
            chosen.append(s)
            if len(chosen) == 3:
                return chosen
    raise RuntimeError(f'{pid}: not enough distinct seeds')


def summarize(rep):
    inband = [abs(r['delta']) for r in rep['rows'] if not r['note'] and 50 <= r['center_hz'] <= 8000]
    edge = [abs(r['delta']) for r in rep['rows'] if not r['note'] and not (50 <= r['center_hz'] <= 8000)]
    return {'ok': bool(rep['ok']),
            'max_band_delta_50_8k': round(float(max(inband)), 2) if inband else None,
            'max_band_delta_edges': round(float(max(edge)), 2) if edge else None,
            'lufs_delta': round(float(rep['lufs_delta']), 2) if rep['lufs_delta'] is not None else None,
            'corr_delta': round(float(rep['corr_delta']), 3) if rep['corr_delta'] is not None else None,
            'slope_delta': round(float(rep['slope_delta']), 2) if rep['slope_delta'] is not None else None}


def main():
    out = {'vary': VARY, 'presets': {}, 'envelope_check': {}}

    for pid in PRESETS:
        seeds = pick_seeds(pid)
        print(f'{pid}: seeds {seeds}', flush=True)
        entry = {'seeds': seeds, 'runs': [], 'pairwise_measured_rms': []}
        measured = []
        for s in seeds:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rep = verify_engine_kwargs(preset=pid, seed=s, vary=VARY)
            text = buf.getvalue()
            with open(f'report/vary_{pid}_{s}.txt', 'w', encoding='utf-8') as fh:
                fh.write(text[text.rfind('=== verify'):])
            summ = summarize(rep)
            summ['seed'] = s
            entry['runs'].append(summ)
            measured.append([(r['center_hz'], r['measured']) for r in rep['rows']])
            print(f'  seed {s}: {"PASS" if rep["ok"] else "FAIL"} {summ}', flush=True)
        for i in range(3):
            for j in range(i + 1, 3):
                entry['pairwise_measured_rms'].append(
                    round(band_rms_db(measured[i], measured[j]), 2))
        out['presets'][pid] = entry

    # Envelope enforcement: brown_abyss (edge preset) at vary 1.0
    env = FAMILY_ENVELOPES['brown']['slope']
    slopes = []
    for s in (3, 17, 42, 101, 9001):
        fn, *_ = sample_variation('brown_abyss', s, 1.0)
        slopes.append(round(predict_fitted_slope(fn), 2))
    out['envelope_check'] = {'preset': 'brown_abyss', 'vary': 1.0,
                             'envelope': list(env), 'sampled_slopes': slopes,
                             'ok': all(env[0] <= x <= env[1] for x in slopes)}

    with open('report/vary_acceptance.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1), flush=True)
    print('ALL PASS:', all(r['ok'] for p in out['presets'].values() for r in p['runs']))
    print('ALL DISTINCT:', all(all(d >= 1.0 for d in p['pairwise_measured_rms'])
                               for p in out['presets'].values()))
    print('ENVELOPE OK:', out['envelope_check']['ok'])


if __name__ == '__main__':
    main()
