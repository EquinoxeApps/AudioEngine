#!/usr/bin/env python3
"""Fit preset SpectrumSpec parameters to the competitor measurement clusters.

For each preset, takes the median relative (re 1 kHz) 1/3-octave band
profile across its cluster of measured files and grid-searches
slope / plateau / lowpass knee / order / hp to minimize RMS error.
Prints the fitted parameters to bake into presets.py.
"""

import json
import itertools
import numpy as np

from spectrum import SpectrumSpec, THIRD_OCTAVE_CENTERS

JSONS = {
    'white': r'C:\Users\alexa\Downloads\white_noise_analysis.json',
    'pink': r'C:\Users\alexa\Downloads\pink_noise_analysis.json',
    'brown': r'C:\Users\alexa\Downloads\brown_noise_analysis.json',
}

# preset id -> (json key, filename substring filter)
CLUSTERS = {
    'white_classic': ('white', ['black screen']),
    'white_dark': ('white', ['star field', 'sleep & relaxation', 'fall asleep - good night']),
    'pink_textbook': ('pink', ['pomodoro']),
    'pink_deep': ('pink', ['soothing deep pink', 'thick pink']),
    'pink_warm_432': ('pink', ['432']),
    'brown_standard': ('brown', ['academic brown', 'study smarter', 'healing brown']),
    'brown_abyss': ('brown', ['deep focus']),
}

FIT_MIN_HZ, FIT_MAX_HZ = 31.5, 12500.0
FLOOR = -90.0

GRID = {
    'slope': np.arange(0.0, -18.5, -0.5),
    'plateau': [None, 30.0, 45.0, 60.0, 80.0, 100.0, 130.0, 160.0],
    'knee': [None, 600.0, 800.0, 1200.0, 1600.0, 2000.0, 2500.0, 3200.0, 4000.0, 6000.0, 9000.0],
    'order': [2, 3, 4, 6, 8],
    'hp': [8.0, 15.0, 25.0, 40.0, 60.0, 80.0],
}


def cluster_median(json_key, substrings):
    data = json.load(open(JSONS[json_key], encoding='utf-8'))
    files = [d for d in data if any(s in d['file'].lower() for s in substrings)]
    assert files, f"empty cluster {substrings}"
    centers = np.array([b['center_hz'] for b in files[0]['third_octave_bands']], float)
    rel = []
    for d in files:
        lev = np.array([b['level_dbfs'] for b in d['third_octave_bands']])
        rel.append(lev - lev[list(centers).index(1000)])
    med = np.median(rel, axis=0)
    return files, centers, med


def fit(centers, med):
    mask = (centers >= FIT_MIN_HZ) & (centers <= FIT_MAX_HZ) & (med > FLOOR)
    f = centers[mask]
    target = med[mask]
    best = None
    for slope, plateau, knee, order, hp in itertools.product(
            GRID['slope'], GRID['plateau'], GRID['knee'], GRID['order'], GRID['hp']):
        if knee is None and order != 2:
            continue  # order irrelevant without a knee; avoid duplicate evals
        spec = SpectrumSpec(slope_db_per_octave=float(slope), plateau_hz=plateau,
                            lowpass_knee_hz=knee, lowpass_order=order, hp_hz=hp)
        err = spec.gain_db(f) - target
        rms = float(np.sqrt(np.mean(err ** 2)))
        if best is None or rms < best[0]:
            best = (rms, slope, plateau, knee, order, hp)
    return best


def main():
    for pid, (json_key, subs) in CLUSTERS.items():
        files, centers, med = cluster_median(json_key, subs)
        rms, slope, plateau, knee, order, hp = fit(centers, med)
        lufs = np.median([d['loudness']['lufs_integrated'] for d in files])
        rho_bb = np.median([d['stereo_correlation']['broadband'] for d in files])
        rho_lo = np.median([d['stereo_correlation']['low'] for d in files])
        rho_mid = np.median([d['stereo_correlation']['mid'] for d in files])
        rho_hi = np.median([d['stereo_correlation']['high'] for d in files])
        print(f"{pid}  (n={len(files)}, fit RMS {rms:.2f} dB)")
        print(f"  slope={slope}, plateau={plateau}, knee={knee}, order={order}, hp={hp}")
        print(f"  LUFS={lufs:.1f}  rho bb={rho_bb:.2f} low={rho_lo:.2f} mid={rho_mid:.2f} high={rho_hi:.2f}")
        # show residual at key bands
        spec = SpectrumSpec(slope_db_per_octave=float(slope), plateau_hz=plateau,
                            lowpass_knee_hz=knee, lowpass_order=order, hp_hz=hp)
        f = np.array(THIRD_OCTAVE_CENTERS, float)
        resid = spec.gain_db(f) - med
        show = [20, 40, 100, 250, 1000, 2000, 4000, 8000, 12500]
        idx = [list(f).index(float(s)) for s in show]
        print("  resid:", {int(f[i]): round(float(resid[i]), 1) for i in idx})


if __name__ == '__main__':
    main()
