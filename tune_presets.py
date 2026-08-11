#!/usr/bin/env python3
"""Grid-tune preset parameters with the analyzer in the loop.

For each preset, renders 60 s candidates and picks the parameters minimizing
  cost = 2*|measured_slope - cluster_slope| + bandRMS/10 + |dCentroid|/500
so the preset *measures* like the cluster it is named after, not just its own
target curve. pink_textbook already measures on-cluster and is skipped.
"""

import json
import os
import sys
import itertools

import numpy as np

from app import BabyNoiseEngineOptimized
from match import run_analyzer
from spectrum import SpectrumSpec
from presets import PRESETS

JSONS = {'white': r'C:\Users\alexa\Downloads\white_noise_analysis.json',
         'pink': r'C:\Users\alexa\Downloads\pink_noise_analysis.json',
         'brown': r'C:\Users\alexa\Downloads\brown_noise_analysis.json'}
CLUSTERS = {
    'white_classic': ('white', ['black screen']),
    'white_dark': ('white', ['star field', 'sleep & relaxation', 'fall asleep - good night']),
    'pink_textbook': ('pink', ['pomodoro']),
    'pink_deep': ('pink', ['soothing deep pink', 'thick pink']),
    'pink_warm_432': ('pink', ['432']),
    'brown_standard': ('brown', ['academic brown', 'study smarter', 'healing brown']),
    'brown_abyss': ('brown', ['deep focus']),
}
# (slope grid, plateau grid, (knee, order) grid, hp)
GRIDS = {
    'white_classic': ((-0.5, -1.0, -1.5, -2.0), (100.0, 160.0),
                      ((2500.0, 2), (3500.0, 2), (2500.0, 3)), (80.0,)),
    'white_dark': ((-8.5, -9.0, -9.5), (80.0, 110.0, 160.0),
                   ((2000.0, 2), (2500.0, 2), (None, 2)), (60.0,)),
    'pink_warm_432': ((-6.5, -7.0, -7.5), (100.0, 160.0),
                      ((2000.0, 2), (None, 2)), (60.0,)),
    'pink_deep': ((-13.0, -13.5, -14.0), (60.0, 80.0),
                  ((800.0, 3), (800.0, 4), (1000.0, 3)), (25.0,)),
    'brown_standard': ((-11.5, -12.5, -13.5), (100.0, 160.0),
                       ((2000.0, 2), (2500.0, 2), (None, 2)), (8.0,)),
    'brown_abyss': ((-16.0, -16.5, -17.0), (60.0,),
                    ((1000.0, 3), (1000.0, 4)), (40.0,)),
}
TMP = os.path.join('outputs', '_tune.flac')


def cluster_stats(pid):
    key, subs = CLUSTERS[pid]
    data = json.load(open(JSONS[key], encoding='utf-8'))
    files = [d for d in data if any(s in d['file'].lower() for s in subs)]
    centers = np.array([b['center_hz'] for b in files[0]['third_octave_bands']], float)
    rel = []
    for d in files:
        lev = np.array([b['level_dbfs'] for b in d['third_octave_bands']])
        rel.append(lev - lev[list(centers).index(1000)])
    return {
        'slope': float(np.median([d['spectral']['slope_db_per_octave'] for d in files])),
        'centroid': float(np.median([d['spectral']['centroid_hz'] for d in files])),
        'centers': centers,
        'bands_rel': np.median(rel, axis=0),
    }


def band_rms(spec, cs):
    f = cs['centers']
    mask = (f >= 31.5) & (f <= 12500) & (cs['bands_rel'] > -88)
    exp = spec.gain_db(f) + 10 * np.log10(f / 1000.0)
    err = exp[mask] - cs['bands_rel'][mask]
    return float(np.sqrt(np.mean(err ** 2)))


def tune(pid):
    cs = cluster_stats(pid)
    slopes, plateaus, knees, hps = GRIDS[pid]
    extra = {}
    if pid == 'pink_warm_432':
        extra['band_boosts'] = [(432.0, 2.5, 1.0)]
    results = []
    for slope, plateau, (knee, order), hp in itertools.product(slopes, plateaus, knees, hps):
        spec = SpectrumSpec(slope_db_per_octave=slope, plateau_hz=plateau,
                            lowpass_knee_hz=knee, lowpass_order=order, hp_hz=hp,
                            **extra)
        e = BabyNoiseEngineOptimized(spec=spec, noise_type=pid.split('_')[0],
                                     duration_str='60 sec', seed=31337,
                                     target_lufs=-20.0)
        e.generate_and_save_optimized(TMP)
        a = run_analyzer(TMP)
        os.remove(TMP)
        s = a['spectral']
        rms = band_rms(spec, cs)
        cost = (2.0 * abs(s['slope_db_per_octave'] - cs['slope'])
                + rms / 10.0
                + abs(s['centroid_hz'] - cs['centroid']) / 500.0)
        results.append((cost, slope, plateau, knee, order, hp,
                        s['slope_db_per_octave'], s['centroid_hz'], rms))
        print(f"  {pid} slope={slope} plateau={plateau} knee={knee}o{order}: "
              f"measured {s['slope_db_per_octave']:6.2f} centroid {s['centroid_hz']:5.0f} "
              f"rms {rms:5.2f} cost {cost:5.2f}", flush=True)
    results.sort()
    c, sl, pl, kn, od, hp, msl, mce, rms = results[0]
    print(f"BEST {pid}: slope={sl} plateau={pl} knee={kn} order={od} hp={hp} -> "
          f"measured slope {msl:.2f} (cluster {cs['slope']:.2f}), centroid {mce:.0f} "
          f"(cluster {cs['centroid']:.0f}), band RMS {rms:.2f}", flush=True)


if __name__ == '__main__':
    pids = sys.argv[1:] or list(GRIDS)
    for pid in pids:
        tune(pid)
