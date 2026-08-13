#!/usr/bin/env python3
"""Sub-20 Hz power check for all brown/pink band-curve presets (F1).

The analyzer starts at 20 Hz and cannot see infrasonic energy, so this
measures it directly: render 60 s per preset, Welch (nperseg=2^17), share of
total power below 20 Hz. brown_depths has the hard <5% gate; the rest are
reported (their 17.8-20 Hz sliver is legitimate 20 Hz-band content).
"""

import os
import tempfile

import numpy as np
import scipy.signal as signal
import soundfile as sf

from app import BabyNoiseEngineOptimized
from presets import PRESETS

BAND_PRESETS = [pid for pid, p in sorted(PRESETS.items())
                if 'bands' in p and pid.split('_')[0] in ('brown', 'pink')]


def sub20_fraction(pid, seconds=60):
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'x.flac')
        BabyNoiseEngineOptimized(preset=pid, duration_str=f'{seconds} sec',
                                 seed=99).generate_and_save_optimized(path)
        x, fs = sf.read(path)
    f, psd = signal.welch(x.mean(axis=1), fs=fs, nperseg=1 << 17)
    return float(psd[f < 20.0].sum() / psd.sum())


if __name__ == '__main__':
    for pid in BAND_PRESETS:
        frac = sub20_fraction(pid)
        gate = '  (gate: <5%)' if pid == 'brown_depths' else ''
        flag = 'PASS' if pid != 'brown_depths' or frac < 0.05 else 'FAIL'
        print(f'{pid:20s} {frac * 100:6.2f}%  {flag}{gate}', flush=True)
