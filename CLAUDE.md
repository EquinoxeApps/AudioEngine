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
├── presets.py          # Preset catalog (7 parametric + mined band-curve entries)
├── variation.py        # Seeded spectral variation (--vary): sample_variation
├── envelopes.py        # Generated per-family variation envelopes (mine_presets.py)
├── mine_presets.py     # Dev tool: cluster corpus into masters, emit band-curve presets
├── test_engine.py      # unittest suite
├── corrections.json    # Stored closed-loop spectral corrections
├── web_app.py          # Flask web application
├── templates/index.html# Web UI
├── report/             # v4 closed-loop verification tables (historical)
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
  band levels (analyzer JSON). Interpolates in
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
  (low 20-250 Hz / mid 250-4k / high 4k-22.8k, matching the analyzer). The
  per-band targets are cross-faded into one correlation profile rho(f) and
  both source weights are derived from it per bin (sqrt(|rho|) shared,
  sqrt(1-|rho|) independent), so the blend is power-preserving: each
  channel's spectrum is the target curve whatever the correlation targets.
  A design-time calibration predicts what the analyzer will report (inner
  products of the bandpassed FIRs) and pre-compensates the blend for
  bandpass-skirt leakage. If a target is unreachable (predicted reading more
  than 0.05 off after calibration) the engine prints a warning; the
  prediction is exposed as `SpectralProcessor.predicted_correlations` and
  `engine.analysis_target['correlation_predicted']`.

### Engine modes (`BabyNoiseEngineOptimized`)

First match wins: `match_target` > `preset` > `spec` > noise-family alias.

- **preset**: `--preset <id>`; a `SpectrumSpec` + LUFS + correlation target
  from `presets.py`.
- **spec**: `--slope ...` parametric mode from CLI options.
- **match**: `--match analysis.json`; reproduces a measured spectrum.
- **alias** (default): a bare `noise_type` (`white`/`pink`/`brown`) resolves
  to its preset via `NOISE_PRESET_ALIASES` in `app.py` and renders in preset
  mode: `white` → `white_dark`, `pink` → `pink_textbook`,
  `brown` → `brown_standard`.

### Downstream chain

1. Deterministic PRNG (SHA-256 seed hashing); three sources per chunk
2. Spectral shaping + correlation blending (SpectralProcessor)
3. Two-pass BS.1770-4 LUFS normalization
4. True-peak lookahead limiter (4x oversampled, -1 dBTP ceiling; unity gain
   below the ceiling, no knee)
5. 5-second squared fades

Output is stationary by construction. 48 kHz (only - the K-weighting
constants are 48 kHz) / 24-bit stereo FLAC, 15 s - 12 h (minimum = 2 x the
5 s fades + margin). The file is exactly duration x 48000 samples long.
Same parameters + same seed = bit-identical file.

Renders are written to `<name>.flac.part` and renamed into place when
complete, so an interrupted render never leaves a truncated file at the
final path. If the true-peak guard has to hold the gain below the loudness
target, the engine says so (`engine.render_warning`, shown in the web UI)
and the metadata records the loudness actually reached
(`engine.achieved_lufs`), not the target.

### Stereo correlation

- `correlation` rho in [-1, 1]: 1 = dual-mono, ~0.5 = typical competitor,
  0 = fully wide, <0 = out-of-phase. Optional per-band targets
  `(low, mid, high)` - e.g. `pink_deep` uses `(0, 0, -0.44)` (stable bottom,
  out-of-phase top; -0.44 is what a fully out-of-phase top measures on a
  curve that steep - the cluster's -0.8 is unreachable there).
- Legacy `stereo_width` maps linearly: rho = 1 - width (warns but works).
- Web UI exposes an "Auto" correlation control; presets carry their own
  measured values.

## Presets

Derived from 32 analyzed top-performing YouTube noise videos: the seven
parametric presets were tuned with the analyzer in the loop so each measures
like its cluster; `mine_presets.py` adds one band-curve preset per
additional distinct master in the corpus. Nominal
spec slopes are steeper than measured where a plateau dilutes the
analyzer's fit range; "measures" is the analyzer-fitted slope of the render.

Presets are the only product: a bare noise family is just an alias for one
of them (`NOISE_PRESET_ALIASES` in `app.py`):

| Noise family | Alias for |
|---|---|
| `white` | `white_dark` |
| `pink` | `pink_textbook` |
| `brown` | `brown_standard` |

| Preset id | Measures (dB/oct) | LUFS | rho | Character |
|---|---|---|---|---|
| `white_classic` † | ~-1.2 | -14 | 0.0 | Bright full-spectrum static |
| `white_dark` † | ~-8.0 | -14 | 0.2 | What most "white noise" videos actually are |
| `white_airy` | -8.8 | -17.7 | 0.01 | Fully wide, dark mids, HF rise above 10 kHz |
| `white_balanced` | -4.9 | -14.9 | 0.52 | Halfway white↔pink; study/focus house sound |
| `white_drift` | -8.0 | -14.0 | 0.37 | Dark white with a 16-20 kHz air lift |
| `white_rumble` | -11.0 | -13.0 | 0.36 | Brown-dark "white", strong 40-63 Hz resonant peak |
| `white_soft` | -6.5 | -14.0 | 0.04 | Wide and soft, ragged mids, -59 dBFS HF shelf |
| `white_star` | -8.0 | -14.0 | 0.14 | Dark white with a -70 dBFS HF floor |
| `white_velvet` | +1.5 | -18 ‡ | 0.53 | "Deep white": rising low end into a 250-400 Hz hump |
| `pink_textbook` † | ~-4.6 | -14 | 0.5 | ADHD/Pomodoro cluster |
| `pink_deep` † | ~-14.2 | -17 | 0 / high -0.44 | Soothing/thick cluster |
| `pink_warm_432` † | ~-6.8 | -14.6 | 0.0 | +2.5 dB peak at 432 Hz (Q=1) |
| `pink_classic_deep` | -9.9 | -17.0 | 0.56 | The big-channel default deep pink |
| `pink_cradle` | -5.7 | -21.1 | 0.85 | Near-mono, low end rolled off below ~80 Hz |
| `pink_mono` | -9.2 | -20.2 | 1.0 | Mono, textbook-clean power law |
| `pink_static_bed` | -6.3 | -18.0 | 0.0 | Plateau to 160 Hz, cliff, flat -51 dBFS bed to 20 kHz |
| `pink_thick` | -14.5 | -13.7 § | 0.0 | Very deep, cozy and loud |
| `brown_standard` † | ~-10.8 | -16 | 0.55 | Classic house curve |
| `brown_abyss` † | ~-16.9 | -16 | 0.35 | Depths/deep-focus cluster |
| `brown_healing` | -12.9 | -17.4 | 0.57 | 31-40 Hz peak, 2.5-8 kHz "air" shelf |
| `brown_analog` | -11.4 | -21.7 § | 1.0 | Mono, textbook-clean power law |
| `brown_layered` | -8.6 | -21.1 | 0.0 | Lightest brown; fully wide, flat 20-50 Hz plateau |
| `brown_depths` | -14.4 | -18.5 | 0.87 | Sub-heavy, near-mono, 31.5 Hz peak |
| `brown_lounge` | -10.7 | -18 ‡ | 1.0 | Mono clean power law, quiet lounge master |

† the original seven, parametric `SpectrumSpec` entries. All others are
band-curve presets: the source master's measured 1/3-octave bands rendered
via `curve_from_bands` (same machinery as match mode), mined from the
corpus by `mine_presets.py` (see `report/catalog_mining.md`).
‡ LUFS clamped up from an abnormally quiet source master (-27 / -28 LUFS).
§ Loudness set below the source's: the true-peak ceiling caps these
high-crest spectra (pink_thick -13.0 → -13.7, brown_analog -20.0 → -21.7;
brown_analog also carries `render_lufs_offset` +0.7 to compensate the
analyzer-vs-engine meter bias on extreme sub-heavy content).

Loudness policy for mined/custom presets: carry the source LUFS, except
sources below -22 LUFS are clamped to -18 (mastering accidents), and nothing
ships above -12.5 (`clamp_preset_lufs` in `presets.py`).

### Custom presets

`presets_custom.json` (loaded alongside `presets.py`) holds user-saved
band-curve presets. Snapshot any match target into the catalog:

```bash
python app.py --match analysis.json --match-file "substring" --save-preset brown_myfind
```

Custom presets appear in `--list-presets` and the web dropdown like any
other and verify with `app.py --verify --preset <id>`.

## Variation mode (`--vary`)

`--vary <0-1>` (presets only, built-in and custom) lets the seed perturb the
spectral target itself, so N renders of one preset are N measurably distinct
products, each inside the envelope of what succeeds in the corpus.

- `sample_variation(preset_id, seed, vary)` in `variation.py` is the single
  source of truth: a pure function returning
  `(curve_fn, lufs, corr, corr_bands, expected_bands)`, used by both the
  engine and the verifier — the target is reconstructable without rendering.
- Perturbation model (bounds at vary = 1, scaled linearly): tilt ±2 dB/oct
  pivoting at 1 kHz; low/HF shelf shifts ±1/3 octave as smooth gain ramps;
  2-3 log-frequency Gaussian ripples ≤ ±1.5 dB (Q 0.7-1.2, 60 Hz-6 kHz);
  LUFS ±1.5 (clamped to the family envelope, itself inside [-21, -12.5]);
  per-band ρ ±0.15 (per-band structure preserved, [-1, 1]); broadband ρ is
  derived from the per-band targets by energy weighting when per-band
  structure exists, and sampled independently otherwise (the analyzer's
  measured broadband is the energy-weighted mean of the per-band
  correlations).
- Family envelope (generated `envelopes.py`, from `mine_presets.py
  --emit-envelopes`): the tilt is clamped so the predicted fitted slope of
  the sampled curve never leaves its family's corpus slope bounds, even at
  vary = 1 from an edge preset. Slope prediction mirrors the analyzer
  (PSD-domain fit, 40 Hz-16 kHz, codec-knee backoff).
- Composition order: base preset curve → stored correction → perturbation.
  **Varied curves get no stored corrections** (their fingerprints are
  unique; storing would grow corrections.json unboundedly). A varied
  `--verify` band failure is a composition bug, not something to patch.
- Codec-floor caps of band-curve presets stay ceilings under perturbation
  (down only, never up).

Determinism contract:

1. Same preset + seed + vary → bit-identical file.
2. `--vary 0` or omitted → bit-identical to today's behavior (the audio RNG
   stream is untouched; variation draws come from a separate SHA-256
   sub-stream `seed|vary|preset_id`).
3. `--vary` with `--match` or `--slope` is an error (exact reproduction and
   parametric mode don't variate).
4. Filenames and FLAC metadata record the amount and the seed:
   `..._vary30_seed7_...`, `Seed: 7, ..., Vary: 0.30` in `COMMENT`.

Acceptance: 9/9 closed-loop PASS at vary 0.5 (3 seeds × white_dark /
pink_classic_deep / brown_standard), renders pairwise-distinct (>1.0 dB
band RMS, i.e. different masters by the deduper's criterion) — see
VERIFICATION_REPORT.md.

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
python app.py --verify --preset pink_deep
python app.py --verify --match analysis.json --match-index 3
python app.py --verify --noise brown        # via the brown_standard alias
```

Renders a 300 s test file, runs the external noise-analysis tool, and prints
per-band deltas plus slope/LUFS/correlation deltas vs target. The analyzer
is configured only through the `NOISE_ANALYSIS_PY` / `NOISE_ANALYSIS_SCRIPT`
environment variables (there is no built-in path); rendering never needs
it, and `--verify` without it exits 2 with a clear message. The tool is
currently retired, so this path is exercised by unit tests with a stubbed
analyzer.

Acceptance: bands 50 Hz-8 kHz within +-1.5 dB (+-3 dB for 20-40 Hz and
10-20 kHz), LUFS +-0.5, broadband rho +-0.1, per-band rho +-0.1 (a band
whose target spectrum is entirely at or below the -90 dBFS floor is reported
but not gated - its reading is noise), slope +-0.5 dB/oct. A check that
cannot be made fails: fewer than half the target bands present in the
measurement, or a correlation/slope target with no measured value.

If bands are out of tolerance, up to two correction passes run
automatically on a working copy of the store; a correction is written to
`corrections.json` (keyed by a fingerprint of the target curve) only once a
render confirms it brings the bands inside tolerance, so future renders of
the same target pass first try and a non-converging correction never shapes
production renders. A render that used a stored correction records it in
the FLAC `COMMENT` (`Correction: <fingerprint>:<hash of deltas>`).

Exit codes (`app.py`): 0 = rendered / verification PASS,
1 = render failed / verification FAIL, 2 = invalid arguments or analyzer
not configured.

Analyzer caveats: `rolloff_knee_hz` ~2096.8 Hz is a detection-grid artifact
(derive knees from band curves); `noise_type` is `"unknown"` for most real
files (ignore it); BS.1770 sums channel energies (stereo reads ~3 LU above
mono - do not compensate).

## Usage

### Command line

```bash
python app.py                                  # 30 min pink (pink_textbook alias)
python app.py --noise white                    # white_dark alias
python app.py --noise brown --duration '2 hours'
python app.py --noise brown --duration '2 hours 30 mins'   # parts are summed
python app.py --preset pink_deep --seed 12345
python app.py --preset brown_standard --vary 0.5 --seed 7   # seeded variation
python app.py --verify --preset brown_standard --vary 0.5 --seed 7
python app.py --list-presets
python app.py --slope -8 --plateau 100 --lowpass-knee 2000 --lowpass-order 4 \
    --band-boost 432:2.5:1 --correlation 0.3
python app.py --match competitor.json --match-file "432hz" --lufs -14
python app.py --verify --preset brown_standard
```

The default output name records the seed
(`<preset>_noise_<duration>[_vary<NN>]_seed<N>_optimized.flac`), so renders
that differ only by seed never overwrite each other. Without `--seed` the
seed is derived from the preset id (or match name / spec) and the duration.

### Web interface

```bash
python web_app.py   # http://127.0.0.1:5000
```

Noise-type cards are quick picks for the family aliases; the preset dropdown
is the primary control, plus a stereo-correlation control.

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

# Bare noise family renders via its preset alias (preset mode):
engine = BabyNoiseEngineOptimized(noise_type='brown', duration_str='30 mins')
assert engine.preset_id == 'brown_standard'
```

## Tests

```bash
.venv/Scripts/python -m unittest test_engine -v
```

Covers SpectrumSpec gain-curve construction, chunk-seam continuity
(sample-exact chunked vs one-shot), determinism (identical bytes per seed),
noise-family → preset alias resolution (and TypeError for removed kwargs),
correlation targeting (broadband/mono/wide/per-band/negative, legacy width
mapping), match-mode JSON parsing (single object, array+index, substring,
ambiguity errors), blend power preservation, correlation-calibration
reporting, the verifier gates and correction lifecycle (stubbed analyzer),
CLI exit codes, the file contract (seed in name and metadata, exact length,
no partial files), duration parsing and the limiter's static gain.

The analyzer-driven dev scripts (`tune_presets.py`, `final_verification.py`,
`vary_acceptance_run.py`, the `verify.py` wrapper) and `sub20_check.py` were
removed with the analyzer's retirement; they live on in git history
(`render-v4` tag) and their results in `report/` and VERIFICATION_REPORT.md.

## Dependencies

numpy, scipy, soundfile, flask, mutagen (optional; metadata only). No others.

## Reproducibility

- Seeds hashed with SHA-256 (cross-platform, PYTHONHASHSEED independent)
- Same parameters + same seed = bit-identical output
- The spectral shaper is pure numpy/scipy FFT math - fully deterministic
- Bit-identity assumes the library versions pinned in `requirements.txt`
  (numpy, scipy, soundfile, mutagen determine the RNG stream, FFT rounding
  and FLAC bytes) and the same `corrections.json`. No wall-clock value is
  written to the file.
- Render versions (git tags `render-v3`, `render-v4`); the FLAC `ENCODER` tag
  records the version ("AudioEngine v5.0"):
  - **v4 differs from v3 for the same seed**: infrasonic HP on band curves,
    run-local codec-floor caps, |H|^4 analyzer mirror, meter/fade fixes.
  - **v5 differs from v4 for the same seed**: power-preserving stereo blend
    (v4 notched each channel up to 3 dB at the 250 Hz / 4 kHz crossovers
    when adjacent bands had different correlation targets), no limiter knee
    (v4 raised peaks just under the ceiling by up to 0.25 dB), the 5 ms of
    leading silence from the limiter delay is trimmed, the default seed
    follows the preset, and `pink_deep`'s high-band target is -0.44.
    `corrections.json` was migrated analytically so the corrected presets
    keep their v4 band levels (within 0.01 dB by the engine's own model);
    v5 was not re-verified against the analyzer.
