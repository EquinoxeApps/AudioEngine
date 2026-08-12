#!/usr/bin/env python3
"""
Named preset library, derived from the competitor measurement clusters.

Two-stage fitting: fit_presets.py grid-fits cluster median band profiles for
starting parameters; tune_presets.py then refines them with the analyzer in
the loop so each preset *measures* like its cluster (fitted slope, centroid),
not just its own target curve. The nominal spec slopes below are therefore
steeper than the measured slopes where a plateau dilutes the analyzer's fit
range - the measured values are the product targets:

  white_classic   measures ~ -1.2 dB/oct   ("White Noise Black Screen")
  white_dark      measures ~ -8.0 dB/oct   (dark-white cluster)
  pink_textbook   measures ~ -4.6 dB/oct   (ADHD/Pomodoro cluster)
  pink_deep       measures ~-14.2 dB/oct   (soothing/thick cluster)
  pink_warm_432   measures ~ -6.8 dB/oct   (432 Hz boost files)
  brown_standard  measures ~-10.8 dB/oct   (academic/house brown)
  brown_abyss     measures ~-16.9 dB/oct   (deep-focus cluster)
"""

from spectrum import SpectrumSpec, curve_from_bands
import json
import os

# Loudness policy for mined/custom presets: sources quieter than
# LUFS_QUIET_FLOOR are mastering accidents (clamped up to LUFS_QUIET_CLAMP);
# nothing ships louder than LUFS_MAX.
LUFS_QUIET_FLOOR = -22.0
LUFS_QUIET_CLAMP = -18.0
LUFS_MAX = -12.5


def clamp_preset_lufs(lufs):
    """Apply the catalog loudness policy. Returns (clamped_lufs, note_or_None)."""
    lufs = float(lufs)
    if lufs > LUFS_MAX:
        return LUFS_MAX, f'clamped from {lufs:.1f} to {LUFS_MAX} LUFS (catalog ceiling)'
    if lufs < LUFS_QUIET_FLOOR:
        return LUFS_QUIET_CLAMP, (f'clamped from {lufs:.1f} to {LUFS_QUIET_CLAMP} LUFS '
                                  '(source master was abnormally quiet)')
    return lufs, None

PRESETS = {
    'white_classic': {
        'spec': SpectrumSpec(slope_db_per_octave=-3.0, plateau_hz=100.0,
                             lowpass_knee_hz=2500.0, lowpass_order=3, hp_hz=80.0),
        'lufs': -14.0,
        'measured_slope': -1.2,
        'correlation': 0.0,
        'description': "Bright full-spectrum static ('White Noise Black Screen' cluster; "
                       "measures ~-1.2 dB/oct)",
    },
    'white_dark': {
        'spec': SpectrumSpec(slope_db_per_octave=-9.5, plateau_hz=80.0,
                             hp_hz=60.0),
        'lufs': -14.0,
        'measured_slope': -8.1,
        'correlation': 0.2,
        'description': 'What most "white noise" videos actually are: dark, warm, soft top '
                       '(measures ~-8.0 dB/oct)',
    },
    'pink_textbook': {
        'spec': SpectrumSpec(slope_db_per_octave=-4.5, plateau_hz=45.0,
                             lowpass_knee_hz=2000.0, lowpass_order=2, hp_hz=15.0),
        'lufs': -14.0,
        'measured_slope': -4.6,
        'correlation': 0.5,
        'description': 'The ADHD/Pomodoro cluster: balanced pink with gentle HF taper '
                       '(measures ~-4.6 dB/oct)',
    },
    'pink_deep': {
        'spec': SpectrumSpec(slope_db_per_octave=-13.5, plateau_hz=60.0,
                             lowpass_knee_hz=1000.0, lowpass_order=3, hp_hz=25.0),
        'lufs': -17.0,
        'measured_slope': -14.2,
        'correlation': 0.0,
        'correlation_bands': (0.0, 0.0, -0.8),
        'description': '"Soothing/thick" cluster: energy below ~160 Hz, stable bottom, '
                       'strongly out-of-phase top (measures ~-14.2 dB/oct)',
    },
    'pink_warm_432': {
        'spec': SpectrumSpec(slope_db_per_octave=-8.5, plateau_hz=80.0, hp_hz=60.0,
                             band_boosts=[(432.0, 2.5, 1.0)]),
        'lufs': -14.6,
        'measured_slope': -6.8,
        'correlation': 0.0,
        'description': 'Warm pink with the "432 Hz boost" competitor signature peak '
                       '(measures ~-6.8 dB/oct)',
    },
    'brown_standard': {
        'spec': SpectrumSpec(slope_db_per_octave=-12.5, plateau_hz=100.0,
                             lowpass_knee_hz=2000.0, lowpass_order=2, hp_hz=8.0),
        'lufs': -16.0,
        'measured_slope': -10.8,
        'correlation': 0.55,
        'description': 'Classic house brown, confirmed by the data; solid center, '
                       'spacious top, audible on phone speakers (measures ~-10.8 dB/oct)',
    },
    'brown_abyss': {
        'spec': SpectrumSpec(slope_db_per_octave=-16.5, plateau_hz=60.0,
                             lowpass_knee_hz=1000.0, lowpass_order=3, hp_hz=40.0),
        'lufs': -16.0,
        'measured_slope': -16.9,
        'correlation': 0.35,
        'description': '"Depths/deep focus" cluster: sub-heavy, headphone-oriented '
                       '(measures ~-16.9 dB/oct)',
    },
}


# ---------------------------------------------------------------------------
# Preset entries: spec-based (above) or band-curve-based (mined masters)
# ---------------------------------------------------------------------------

def preset_gain_fn(entry):
    """Gain-curve callable for a preset entry.

    Entries carry either 'spec' (SpectrumSpec, parametric) or 'bands'
    (measured 1/3-octave [center_hz, level_dbfs] pairs, rendered via the
    same curve_from_bands machinery as match mode).
    """
    if 'bands' in entry:
        return curve_from_bands(entry['bands'])
    return entry['spec'].gain_db


def preset_target_bands(entry):
    """The preset's expected 1/3-octave band levels [(center_hz, level)].

    For band-curve entries these are the source measurements (absolute
    dBFS); for spec entries they are computed from the parametric response
    (relative, 0 dB-anchored at 1 kHz) plus the band-bandwidth tilt.
    """
    import numpy as np
    from spectrum import THIRD_OCTAVE_CENTERS
    if 'bands' in entry:
        return [(float(c), float(l)) for c, l in entry['bands']]
    centers = np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64)
    levels = entry['spec'].gain_db(centers) + 10.0 * np.log10(centers / 1000.0)
    return list(zip(centers.tolist(), levels.tolist()))


# ---------------------------------------------------------------------------
# Custom presets (presets_custom.json, e.g. from --save-preset)
# ---------------------------------------------------------------------------

_CUSTOM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'presets_custom.json')


def load_custom_presets(path=_CUSTOM_PATH):
    """Load custom band-curve presets from JSON ({} if the file is absent)."""
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    for pid, entry in data.items():
        if 'bands' not in entry:
            raise ValueError(f"Custom preset {pid!r} must carry 'bands'")
    return data


def save_custom_preset(preset_id, entry, path=_CUSTOM_PATH):
    """Append or update a custom preset in presets_custom.json."""
    import re
    if not re.fullmatch(r'[a-z][a-z0-9_]*', preset_id):
        raise ValueError(f"Invalid preset id {preset_id!r} "
                         "(lowercase letters/digits/underscores, start with a letter)")
    if preset_id in PRESETS and preset_id not in load_custom_presets(path):
        raise ValueError(f"{preset_id!r} is a built-in preset; choose another id")
    store = load_custom_presets(path)
    store[preset_id] = entry
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(store, fh, indent=1)


def preset_entry_from_match(target, description=None):
    """Build a band-curve preset entry from a match.MatchTarget."""
    lufs, note = clamp_preset_lufs(target.lufs)
    desc = description or f'Snapshot of {target.name}'
    if note:
        desc += f' ({note})'
    return {
        'bands': [[float(c), float(l)] for c, l in target.source_bands],
        'lufs': lufs,
        'correlation': float(target.correlation),
        'correlation_bands': [float(x) for x in target.correlation_bands],
        'measured_slope': float(target.slope),
        'description': desc,
    }


# Custom presets merge into the catalog at import time.
PRESETS.update(load_custom_presets())
