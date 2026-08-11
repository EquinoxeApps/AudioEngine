#!/usr/bin/env python3
"""
Named preset library, derived from the competitor measurement clusters
(see fit_presets.py for the fitting procedure and the analysis JSONs for
the raw data). Each preset is a SpectrumSpec plus LUFS and stereo
correlation targets.
"""

from spectrum import SpectrumSpec

PRESETS = {
    'white_classic': {
        'spec': SpectrumSpec(slope_db_per_octave=-0.5, plateau_hz=160.0,
                             lowpass_knee_hz=2500.0, lowpass_order=2, hp_hz=80.0),
        'lufs': -14.0,
        'correlation': 0.0,
        'description': "Bright full-spectrum static ('White Noise Black Screen' cluster)",
    },
    'white_dark': {
        'spec': SpectrumSpec(slope_db_per_octave=-8.0, plateau_hz=160.0,
                             lowpass_knee_hz=2000.0, lowpass_order=2, hp_hz=60.0),
        'lufs': -14.0,
        'correlation': 0.2,
        'description': 'What most "white noise" videos actually are: dark, warm, soft top',
    },
    'pink_textbook': {
        'spec': SpectrumSpec(slope_db_per_octave=-4.5, plateau_hz=45.0,
                             lowpass_knee_hz=2000.0, lowpass_order=2, hp_hz=15.0),
        'lufs': -14.0,
        'correlation': 0.5,
        'description': 'The ADHD/Pomodoro cluster: balanced pink with gentle HF taper',
    },
    'pink_deep': {
        'spec': SpectrumSpec(slope_db_per_octave=-14.0, plateau_hz=60.0,
                             lowpass_knee_hz=800.0, lowpass_order=4, hp_hz=25.0),
        'lufs': -17.0,
        'correlation': 0.0,
        'correlation_bands': (0.0, 0.0, -0.8),
        'description': '"Soothing/thick" cluster: energy below ~160 Hz, stable bottom, '
                       'strongly out-of-phase top (very wide)',
    },
    'pink_warm_432': {
        'spec': SpectrumSpec(slope_db_per_octave=-7.0, plateau_hz=160.0,
                             lowpass_knee_hz=2000.0, lowpass_order=2, hp_hz=60.0,
                             band_boosts=[(432.0, 2.5, 1.0)]),
        'lufs': -14.6,
        'correlation': 0.0,
        'description': 'Warm pink with the "432 Hz boost" competitor signature peak',
    },
    'brown_standard': {
        'spec': SpectrumSpec(slope_db_per_octave=-11.5, plateau_hz=160.0,
                             lowpass_knee_hz=2000.0, lowpass_order=2, hp_hz=8.0),
        'lufs': -16.0,
        'correlation': 0.55,
        'description': 'Classic house brown, confirmed by the data; solid center, '
                       'spacious top, audible on phone speakers',
    },
    'brown_abyss': {
        'spec': SpectrumSpec(slope_db_per_octave=-17.0, plateau_hz=60.0,
                             lowpass_knee_hz=1000.0, lowpass_order=4, hp_hz=40.0),
        'lufs': -16.0,
        'correlation': 0.35,
        'description': '"Depths/deep focus" cluster: sub-heavy, headphone-oriented',
    },
}
