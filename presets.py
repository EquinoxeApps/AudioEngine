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

from spectrum import SpectrumSpec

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
