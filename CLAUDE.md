# AudioEngine - Parametric Noise Synthesis Engine

## Overview

AudioEngine is a professional-grade noise generation application that creates high-quality white, pink, and brown noise audio files. Originally designed to help babies sleep, the application is equally effective for adults seeking relaxation, focus, or sleep assistance.

The spectral-shaping stage is **parametric and analysis-driven**: instead of three hardcoded noise types, a single parametric model (`SpectrumSpec`) describes any target spectrum — broadband slope, low-end plateau, high-frequency low-pass knee, parametric band boosts — and **match mode** can reproduce the measured spectrum of any competitor audio file from an analyzer JSON, with closed-loop verification.

The application consists of two main components:
1. **Core Audio Engine** (`app.py` + `spectrum.py`) - DSP noise generator
2. **Web Interface** (`web_app.py` + `templates/index.html`) - Flask app with real-time progress tracking

## Architecture

### Files

```
AudioEngine/
├── app.py              # Core engine (two-pass render, LUFS, limiter, fades, CLI)
├── spectrum.py         # Parametric spectral core (see below)
├── match.py            # Match mode + closed-loop verification
├── presets.py          # Named preset library (competitor-cluster derived)
├── legacy_curves.py    # Measured pre-refactor curves (generated, do not edit)
├── fit_presets.py      # Dev tool: grid-fit preset params to cluster medians
├── capture_baselines.py# Dev tool: render + analyze regression baselines
├── verify.py           # `python verify.py ...` == `python app.py --verify ...`
├── final_verification.py  # Full verification suite, writes report/
├── test_engine.py      # unittest suite
├── baselines/          # Pre-refactor analyzer JSONs (renders regenerable)
├── corrections.json    # Stored closed-loop spectral corrections
├── web_app.py          # Flask web application
├── templates/index.html# Web UI
└── outputs/            # Generated audio files
```

### `spectrum.py` - the parametric core

- **`SpectrumSpec`** dataclass: `slope_db_per_octave` (+2 to -18; PSD domain),
  `plateau_hz` (low-end shelf, None = slope continues to the high-pass),
  `lowpass_knee_hz` + `lowpass_order` (2-8), `band_boosts`
  (list of `(freq_hz, gain_db, q)`, exact RBJ peaking responses), `hp_hz`
  (infrasonic high-pass, default 8 Hz). `spec.gain_db(freqs)` returns the
  magnitude response in dB, anchored to 0 dB at 1 kHz.
- **`curve_from_bands(bands)`** builds a gain curve from measured 1/3-octave
  band levels (analyzer JSON or legacy baselines). Interpolates in
  log-frequency/dB, converts band-integrated levels to a PSD response
  (removes the +3 dB/oct third-octave bandwidth tilt), and treats bands at or
  below -90 dBFS as ceilings ("at most this level", never chased - that's
  codec/noise floor).
- **`SpectralProcessor`** applies the curve to streamed audio via overlap-save
  FFT convolution (32 768-tap linear-phase FIR, Kaiser window): exact linear
  convolution carried across chunks, so chunk seams are sample-perfect and
  memory is constant regardless of duration. It also blends three noise
  sources (shared bed + independent per-channel) in the frequency domain to
  hit a target interchannel **correlation** rho, optionally per band
  (low 20-250 Hz / mid 250-4k / high 4k-22.8k, matching the analyzer). A
  design-time calibration predicts what the analyzer will report (inner
  products of the bandpassed FIRs) and pre-compensates the blend for
  bandpass-skirt leakage.

### Engine modes (`BabyNoiseEngineOptimized`)

First match wins: `match_target` > `preset` > `spec` > legacy.

- **legacy** (default): `noise_type`/`audience`/`profile`/`brown_variant` map
  onto measured pre-refactor curves (`legacy_curves.py`, captured from the
  old engine's 300 s renders - see `baselines/`), so existing behavior is
  preserved by construction and verified against the baseline analyses.
- **preset**: `--preset <id>`; a `SpectrumSpec` + LUFS + correlation target
  from `presets.py`.
- **spec**: `--slope ...` parametric mode from CLI options.
- **match**: `--match analysis.json`; reproduces a measured spectrum.

### Downstream chain (unchanged)

1. Deterministic PRNG (SHA-256 seed hashing); three sources per chunk
2. Spectral shaping + correlation blending (SpectralProcessor)
3. Organic dynamics (smooth texture only): spectral drift, stereo wander,
   amplitude breathing (adult line only)
4. Two-pass BS.1770-4 LUFS normalization
5. True-peak lookahead limiter (4x oversampled, -1 dBTP ceiling, soft knee)
6. 5-second squared fades

Output: 48 kHz / 24-bit stereo FLAC, 1 min - 12 h. Same parameters + same
seed = bit-identical file.

### Stereo correlation

- `correlation` rho in [-1, 1]: 1 = dual-mono, ~0.5 = typical competitor,
  0 = fully wide, <0 = out-of-phase. Optional per-band targets
  `(low, mid, high)` - e.g. `pink_deep` uses `(0, 0, -0.8)` (stable bottom,
  very wide top).
- Legacy `stereo_width` maps linearly: rho = 1 - width (warns but works).
- Web UI exposes an "Auto" correlation control; presets carry their own
  measured values.

## Presets

Derived from 30 analyzed top-performing YouTube noise videos:
`fit_presets.py` grid-fits cluster median band profiles for starting
parameters, then `tune_presets.py` refines them with the analyzer in the
loop so each preset measures like its cluster. Nominal spec slopes are
steeper than measured where a plateau dilutes the analyzer's fit range;
"measures" is the analyzer-fitted slope of the render.

| Preset id | Measures (dB/oct) | Knee | LUFS | rho | Character |
|---|---|---|---|---|---|
| `white_classic` | ~-1.2 | 2.5k o3 | -14 | 0.0 | Bright full-spectrum static |
| `white_dark` | ~-8.0 | none | -14 | 0.2 | What most "white noise" videos actually are |
| `pink_textbook` | ~-4.6 | 2k o2 | -14 | 0.5 | ADHD/Pomodoro cluster |
| `pink_deep` | ~-14.2 | 1k o3 | -17 | 0 / high -0.8 | Soothing/thick cluster |
| `pink_warm_432` | ~-6.8 | none | -14.6 | 0.0 | +2.5 dB peak at 432 Hz (Q=1) |
| `brown_standard` | ~-10.8 | 2k o2 | -16 | 0.55 | Classic house curve |
| `brown_abyss` | ~-16.9 | 1k o3 | -16 | 0.35 | Depths/deep-focus cluster |

## Match mode

```bash
python app.py --match <analysis.json> [--match-index N | --match-file <substring>]
```

The JSON may be a single analyzer result or an array (select by index or
filename substring; ambiguous selections error with a candidate list).
The target is built from the file's 31 `third_octave_bands` (relative shape),
`lufs_integrated` (absolute level; override with `--lufs`), and
`stereo_correlation` (per-band). Bands below -90 dBFS are treated as
ceilings, never chased (codec/noise floor).

## Closed-loop verification

```bash
python verify.py --preset pink_deep
python verify.py --match analysis.json --match-index 3
python verify.py --noise brown --brown-deep        # legacy configs too
```

Renders a 300 s test file, runs the noise-analysis tool (path configured at
the top of `match.py`, env overrides `NOISE_ANALYSIS_PY` /
`NOISE_ANALYSIS_SCRIPT`), and prints per-band deltas plus slope/LUFS/
correlation deltas vs target. Acceptance: bands 50 Hz-8 kHz within +-1.5 dB
(+-3 dB for 20-40 Hz and 10-20 kHz), LUFS +-0.5, broadband rho +-0.1, slope
+-0.5 dB/oct. If bands are out of tolerance, up to two correction passes run
automatically; corrections are persisted in `corrections.json` (keyed by a
fingerprint of the target curve), so future renders of the same target pass
first try.

Analyzer caveats: `rolloff_knee_hz` ~2096.8 Hz is a detection-grid artifact
(derive knees from band curves); `noise_type` is `"unknown"` for most real
files (ignore it); BS.1770 sums channel energies (stereo reads ~3 LU above
mono - do not compensate).

## Usage

### Command line

```bash
python app.py                                  # 30 min pink (legacy default, baby)
python app.py --noise white --adult --profile tinnitus
python app.py --brown-deep --duration '2 hours'
python app.py --preset pink_deep --seed 12345
python app.py --list-presets
python app.py --slope -8 --plateau 100 --lowpass-knee 2000 --lowpass-order 4 \
    --band-boost 432:2.5:1 --correlation 0.3
python app.py --match competitor.json --match-file "432hz" --lufs -14
python app.py --verify --preset brown_standard
```

### Web interface

```bash
python web_app.py   # http://127.0.0.1:5000
```

Noise-type cards, brown variant, white profiles, audience/texture toggles all
behave as before; new: preset dropdown and stereo-correlation control.

### Programmatic

```python
from app import BabyNoiseEngineOptimized
from spectrum import SpectrumSpec

engine = BabyNoiseEngineOptimized(
    spec=SpectrumSpec(slope_db_per_octave=-8.0, plateau_hz=100.0,
                      lowpass_knee_hz=2000.0, lowpass_order=4),
    duration_str='1 hour', seed=12345, correlation=0.3,
)
engine.generate_and_save_optimized('output.flac')

# Legacy behavior is unchanged:
engine = BabyNoiseEngineOptimized(noise_type='brown', brown_variant='deep',
                                  duration_str='30 mins')
```

## Tests

```bash
.venv/Scripts/python -m unittest test_engine -v
```

Covers SpectrumSpec gain-curve construction, chunk-seam continuity
(sample-exact chunked vs one-shot), determinism (identical bytes per seed),
correlation targeting (broadband/mono/wide/per-band/negative, legacy width
mapping), and match-mode JSON parsing (single object, array+index,
substring, ambiguity errors).

`final_verification.py` runs the whole closed loop over every legacy config,
every preset, and one match per competitor JSON, writing tables to `report/`.

## Dependencies

numpy, scipy, soundfile, flask, mutagen (optional; metadata only). No others.

## Reproducibility

- Seeds hashed with SHA-256 (cross-platform, PYTHONHASHSEED independent)
- Same parameters + same seed = bit-identical output
- The spectral shaper is pure numpy/scipy FFT math - fully deterministic
