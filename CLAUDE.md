# AudioEngine - Parametric Noise Synthesis Engine

## Overview

AudioEngine renders long, stationary white/pink/brown noise files for sleep,
relaxation and focus (it was originally built to help babies sleep). Every
sound is a **target spectrum** - a parametric model (`SpectrumSpec`) or a
measured 1/3-octave band curve - plus a loudness target and a stereo
correlation target. The 24 built-in presets were derived from 32 analyzed
top-performing YouTube noise videos, and **match mode** reproduces the
measured spectrum of any analyzed audio file.

Components:

1. **Engine** - `app.py` (render pipeline, CLI) + `spectrum.py` (spectral core)
2. **Targets** - `presets.py` (catalog), `variation.py` (`--vary`),
   `match.py` (match mode)
3. **Web interface** - `web_app.py` + `templates/index.html` (Flask)

## Files

```
AudioEngine/
├── app.py                # Engine (BabyNoiseEngineOptimized): two-pass render, limiter, LUFS meter, CLI
├── spectrum.py           # SpectrumSpec, curve_from_bands, SpectralProcessor, correction-store helpers
├── match.py              # Match mode: analysis JSON -> MatchTarget (load_match_target)
├── presets.py            # Preset catalog, custom-preset store, clamp_preset_lufs
├── variation.py          # sample_variation (--vary), predict_fitted_slope
├── envelopes.py          # GENERATED per-family envelopes (mine_presets.py --emit-envelopes); do not edit
├── mine_presets.py       # Dev tool: cluster the competitor corpus, write the mining report, emit presets / envelopes
├── corrections.json      # Stored spectral corrections, keyed by curve fingerprint (read-only data)
├── presets_custom.json   # User-saved presets - gitignored; created by the first --save-preset
├── test_engine.py        # unittest suite (115 tests)
├── web_app.py            # Flask app
├── templates/index.html  # Web UI
├── requirements.txt      # Dependency pins
├── VERIFICATION_REPORT.md# Historical (v4) verification report
├── recommendation        # Research memo on audience noise-texture preferences (markdown, not code)
├── report/               # Historical tables: v4 verification (preset_*, match_*, vary_*,
│                         #   summary.json, vary_acceptance.json), legacy_* regression gate,
│                         #   varyfix_* (v3), catalog_mining.md + catalog_summary.json (mining)
├── outputs/              # Web renders (CLI renders go to the cwd or -o)
└── .claude/settings.local.json  # Local Claude Code permissions (committed)
```

## How a render works

`BabyNoiseEngineOptimized` (`app.py`) resolves its target in the
constructor and renders in two passes (`generate_and_save_optimized`):

1. **Resolve the target** (see "Engine modes"): a gain curve (dB vs
   frequency, 0 dB at 1 kHz), a loudness target and correlation targets.
   If `corrections.json` holds a correction for this exact curve, it is
   added on top (see "Stored corrections").
2. **Seed.** An explicit `seed` is used as `seed & 0x7FFFFFFF` (not hashed).
   Without one, the seed is SHA-256 of
   `"<ident>|<duration string>|48000|24"`, where ident is `preset:<id>`,
   `match:<file basename>` or `spec:<repr of the spec>`. The duration
   string is hashed as typed, so `'30 mins'` and `'30 min'` give different
   default seeds. The audio RNG is numpy `default_rng` (PCG64) seeded with
   `base_seed + 1_000_000`.
3. **Draw noise.** One `standard_normal((n, 3))` draw per 1-second chunk,
   scaled by 0.1: column 0 is a shared bed, columns 1-2 are independent
   left/right streams (Gaussian white noise; absolute level comes later).
4. **Shape and blend** with `SpectralProcessor` (below), in blocks of
   3 x 32 768 + 1 = 98 305 samples (full use of a 131 072-point FFT),
   decoupled from the 1-second draws. Overlap-save makes the output
   independent of block boundaries. The shaper is not delay-compensated:
   its first ~0.34 s (half the FIR) ramps up from silence, under the fade-in.
5. **Fades.** 5-second squared fade-in and fade-out by global sample
   position, applied identically in both passes.
6. **Pass 1 - measure.** BS.1770-4 integrated loudness of the faded signal
   (the standard's 48 kHz K-weighting coefficients; 400 ms windows, 100 ms hop;
   absolute gate -70 LUFS, relative gate -10 LU; channel energies summed)
   and its sample peak. Renders longer than 20 min measure only the first
   10 min (the noise is stationary). Progress 0-50 %.
7. **Gain.** `gain = target - measured`, capped at the sample-peak headroom
   to the ceiling + 3 dB (the limiter may shave up to ~3 dB of peaks), and
   1 dB lower again when pass 1 was truncated. If the cap withholds more
   than 0.05 dB, `engine.render_warning` says so (shown in the web UI).
   `engine.achieved_lufs` = measured + applied gain - `render_lufs_offset`
   (what the file should measure). The limiter's effect on loudness is not
   re-measured.
8. **Pass 2 - write.** The RNG is reseeded identically, so the noise is
   bit-identical to pass 1. Fade, gain, then the true-peak lookahead
   limiter: 4x-oversampled peak detection (`resample_poly`, 81-tap
   Kaiser(5) kernel), 5 ms lookahead, 0.5 ms attack, 50 ms release, ceiling
   `peak_limit_dbfs` = -1 dBTP. Unity gain below the ceiling, exactly
   ceiling/peak above it (no knee). The gain follows that target with a
   one-pole envelope: attack while the target is below the envelope,
   release otherwise, decided per sample (so the result does not depend on
   block boundaries). Output is clipped to +-1; the limiter's
   5 ms (240-sample) delay is trimmed from the start and flushed at the
   end, so the file is exactly `int(duration x 48000)` samples. Progress
   50-100 %.
9. **File.** 48 kHz / 24-bit (PCM_24) stereo FLAC, written to
   `<name>.flac.part` and renamed into place when complete. On any error
   the `.part` file is deleted, so an interrupted render never leaves a
   truncated file at the final path.
10. **Tags** (needs mutagen; skipped with a warning without it):
    `TITLE` (preset id, match name or "<Family> Noise"),
    `ALBUM` "Focus & Sleep Sounds", `ARTIST` "AudioEngine",
    `GENRE` "Ambient", `ENCODER` "AudioEngine v6.0", and
    `COMMENT` = `Duration: <min> min, LUFS: <achieved>, Peak limit: -1.0 dBTP,
    Type: <family>, Mode: <mode>, Seed: <seed>[, Preset: <id>][, Match:
    <name>][, Vary: 0.30][, Correction: <fingerprint>:<hash>]`.
    The LUFS recorded is `achieved_lufs`, not the target.

Contract: 48 kHz only (anything else raises - the K-weighting constants are
48 kHz), 24-bit only, stereo, 15 s (2 x 5 s fades + margin) to 12 h.
Output is stationary by construction.

## `spectrum.py` - the spectral core

### `SpectrumSpec`

| Field | Range (default) | Meaning |
|---|---|---|
| `slope_db_per_octave` | -18 to +2 (0) | Broadband PSD slope, pivot 1 kHz |
| `plateau_hz` | 5-2000 Hz or None | Below it the response is flat at the slope's level there; None = slope continues to the high-pass |
| `lowpass_knee_hz`, `lowpass_order` | Hz > 0 or None, 2-8 (4) | Butterworth-magnitude high-frequency roll-off |
| `band_boosts` | list of `(freq_hz, gain_db, q)`, freq and q > 0 | Exact RBJ peaking-biquad magnitude responses |
| `hp_hz`, `hp_order` | 0-100 Hz (8), (2) | Butterworth-magnitude infrasonic high-pass |

`spec.gain_db(freqs)` is the sum of those terms, re-anchored to 0 dB at
1 kHz. Slopes are PSD-domain (per Hz): textbook white 0, pink -3,
brown -6 dB/oct.

### `curve_from_bands(bands)` - measured band curves

Used by match mode, band-curve presets and custom presets. Input: band
levels as `{"center_hz", "level_dbfs"}` dicts or `(center, level)` pairs,
any number of them, at least 2 above the floor (else `ValueError`).

- Bands at or below `FLOOR_DB` = -90 dBFS are codec/noise floor. They act
  only as ceilings ("at most this level", 1 dB under the cap) over their
  own run of floored bands; they are never chased and never clamp
  above-floor bands elsewhere.
- Knots are interpolated in log-frequency/dB onto a fixed 1200-point grid
  (5 Hz-24 kHz) and smoothed (~1/12 octave). Below the lowest band the
  curve continues the measured low-end slope (never rising toward DC).
- Band-integrated levels become a PSD response by removing the third-octave
  bandwidth tilt (-10 log10(f / 1 kHz), i.e. -3 dB/oct).
- An 18 Hz 8th-order Butterworth high-pass keeps energy out of the
  sub-20 Hz region.

### Correction-store helpers

Read side only - nothing in the code writes the store (see "Stored
corrections").

- `curve_fingerprint(fn)`: first 16 hex chars of SHA-256 over the curve at
  the 31 third-octave centers (20 Hz-20 kHz), rounded to 0.01 dB. It covers
  curve shape only, not loudness or correlation.
- `correction_curve(centers, deltas)`: the negated deltas, interpolated in
  log-f, flat above the top band, tapered to 0 over the third-octave below
  20 Hz, ~1/24-octave smoothing.
- `apply_stored_correction(fn, store)` adds the stored correction when the
  fingerprint is in the store.

### `SpectralProcessor` - shaping + stereo blend

- **Filters.** The gain curve is sampled on a 32 768-point grid (DC bin
  zeroed) and turned into 32 768-tap linear-phase FIRs (Kaiser window,
  beta 14); resolution fs / 32 768 = ~1.5 Hz.
- **Streaming.** Overlap-save with the last 32 767 input samples carried
  over: chunked output is sample-identical to one-shot processing, and
  memory is constant for any duration.
- **Correlation blend.** The (low, mid, high) targets are cross-faded into
  one profile rho(f) with 4th-order Butterworth-power crossovers at 250 Hz
  and 4 kHz. Per frequency, left = sqrt(|rho|) x bed + sqrt(1-|rho|) x L,
  right = +-sqrt(|rho|) x bed + sqrt(1-|rho|) x R (minus where rho(f) < 0).
  The weights are power-complementary, so each channel's spectrum is the
  target curve whatever the correlation. rho = 1 everywhere takes a mono
  shortcut (identical channels).
- **Calibration.** The targets are defined as the retired analyzer
  measured them: through 4th-order Butterworth bandpasses (20-250 Hz,
  250 Hz-4 kHz, 4 kHz-22.8 kHz) run forward-backward, i.e. |H|^4 weighting
  (`analyzer_corr_band_weights`). The preset and match values were
  measured that way, so the mirror stays in the render path.
  The processor predicts that reading from its FIRs and adjusts the
  per-band blend values (up to 8 iterations, tolerance 0.01) to
  pre-compensate bandpass-skirt leakage. A target still more than 0.05 off
  prints `WARNING: <band>-band correlation target ... is unreachable`.
  Predictions (broadband, low, mid, high):
  `SpectralProcessor.predicted_correlations`, also exposed as
  `engine.predicted_correlations`. All 24 built-in presets are currently
  reachable.

## Engine modes

First match wins: `match_target` > `preset` > `spec` > `noise_type` alias.

| Mode | Gain curve | Default LUFS | Default correlation |
|---|---|---|---|
| match (`--match`) | `curve_from_bands` of the JSON bands | JSON `lufs_integrated` | JSON per-band values |
| preset (`--preset`) | `spec.gain_db` or `curve_from_bands(bands)` | preset `lufs` | preset `correlation` / `correlation_bands` |
| preset + `--vary` | from `sample_variation` | varied | varied |
| spec (`--slope ...`) | `SpectrumSpec` from CLI options | -14 | 0.0 |
| alias (`--noise`) | renders as preset mode | | |

Aliases (`NOISE_PRESET_ALIASES` in `app.py`): `white` -> `white_dark`,
`pink` -> `pink_textbook`, `brown` -> `brown_standard`. In preset mode the
noise family used in names and metadata is the preset id's prefix.

The CLI picks the mode as `--match` > `--preset` > `--slope` > `--noise`
(default `pink`). `--plateau`, `--lowpass-knee`, `--lowpass-order`,
`--band-boost` and `--hp` only take effect with `--slope`.

### Overrides

- `--lufs` / `target_lufs`: the loudness the file should measure
  (`engine.target_lufs_analyzer`). The engine renders at
  `lufs + render_lufs_offset` (`engine.target_lufs`). The offset is an
  optional preset field; no built-in preset carries one since v6.
- `--correlation` / `correlation`: one broadband rho in [-1, 1]. It
  **clears** per-band targets from the preset, match target or variation
  (unless the API caller also passes `correlation_bands`).
- `--stereo-width` (legacy): rho = 1 - clamp(width, 0, 1); clears per-band
  targets, overrides everything, prints a note.
- When per-band targets exist, the broadband value is not rendered (the
  per-band values are). Without per-band targets, all three bands get the
  broadband value.

Correlation scale: 1 = dual-mono, ~0.5 = typical competitor, 0 = fully
wide, < 0 = out-of-phase.

## Presets

24 built-in presets (`PRESETS` in `presets.py`), of two kinds:

- **Parametric** (†, the original seven): a `SpectrumSpec` tuned with the
  analyzer in the loop so the render measures like its corpus cluster.
  Nominal spec slopes are steeper than measured where a plateau dilutes the
  analyzer's fit range.
- **Band-curve** (the other 17): the source master's measured 1/3-octave
  bands rendered through `curve_from_bands` (same machinery as match mode),
  one per additional distinct master found by `mine_presets.py`
  (see `report/catalog_mining.md`).

"Slope" is the preset's `measured_slope`: the slope the analyzer fitted to
the source master or tuned render (descriptive; no code path acts on it).
rho is broadband; per-band values (low/mid/high) follow in brackets.

| Preset | Slope | LUFS | rho [low/mid/high] | Character |
|---|---|---|---|---|
| `white_classic` † | -1.2 | -14.0 | 0.0 | Bright full-spectrum static |
| `white_dark` † | -8.1 | -14.0 | 0.2 | What most "white noise" videos actually are |
| `white_airy` | -8.8 | -17.68 | 0.007 [0.004/0.018/0.464] | Fully wide, dark mids, HF rise above 10 kHz |
| `white_balanced` | -4.86 | -14.86 | 0.522 [0.598/0.371/0.248] | Halfway white-pink; study/focus house sound |
| `white_drift` | -8.02 | -14.01 | 0.367 [0.416/0.039/0.637] | Dark white with a 16-20 kHz air lift |
| `white_rumble` | -11.05 | -12.96 | 0.365 [0.366/0.304/0.467] | Brown-dark "white", strong 40-63 Hz resonant peak |
| `white_soft` | -6.46 | -14.01 | 0.04 [0.04/0.04/0.18] | Wide and soft, ragged mids, -59 dBFS HF shelf |
| `white_star` | -7.96 | -13.97 | 0.145 [0.127/0.194/0.218] | Dark white with a -70 dBFS HF floor |
| `white_velvet` | +1.54 | -18.0 ‡ | 0.534 [0.579/0.522/0.489] | "Deep white": rising low end into a 250-400 Hz hump |
| `pink_textbook` † | -4.6 | -14.0 | 0.5 | ADHD/Pomodoro cluster |
| `pink_deep` † | -14.2 | -17.0 | 0.0 [0/0/-0.44] | Soothing/thick cluster |
| `pink_warm_432` † | -6.8 | -14.6 | 0.0 | +2.5 dB peak at 432 Hz (Q 1) |
| `pink_classic_deep` | -9.95 | -17.01 | 0.556 [0.552/0.49/0.499] | The big-channel default deep pink |
| `pink_cradle` | -5.7 | -21.09 | 0.851 [0.786/0.943/0.359] | Near-mono, low end rolled off below ~80 Hz |
| `pink_mono` | -9.19 | -20.18 | 1.0 [1/1/1] | Mono, textbook-clean power law |
| `pink_static_bed` | -6.32 | -17.99 | -0.002 [-0.005/0.001/0.086] | Plateau to 160 Hz, cliff, flat -51 dBFS bed to 20 kHz |
| `pink_thick` | -14.47 | -13.7 § | 0.0 [0.002/-0.002/-0.812] | Very deep, cozy and loud |
| `brown_standard` † | -10.8 | -16.0 | 0.55 | Classic house curve |
| `brown_abyss` † | -16.9 | -16.0 | 0.35 | Depths/deep-focus cluster |
| `brown_healing` | -12.86 | -17.42 | 0.566 [0.563/0.549/0.002] | 31-40 Hz peak, 2.5-8 kHz "air" shelf |
| `brown_analog` | -11.41 | -21.7 § | 1.0 [1/1/1] | Mono, textbook-clean power law |
| `brown_layered` | -8.62 | -21.07 | -0.008 [-0.006/-0.003/0.088] | Lightest brown; fully wide, flat 20-50 Hz plateau |
| `brown_depths` | -14.42 | -18.5 | 0.869 [0.841/0.743/0.405] | Sub-heavy, near-mono, 31.5 Hz peak |
| `brown_lounge` | -10.7 | -18.0 ‡ | 1.0 [1/1/1] | Mono clean power law, quiet lounge master |

Parametric specs (slope dB/oct, plateau Hz, low-pass knee/order, HP Hz):

| Preset | Slope | Plateau | Low-pass | HP | Boost |
|---|---|---|---|---|---|
| `white_classic` | -3.0 | 100 | 2500 / 3 | 80 | |
| `white_dark` | -9.5 | 80 | none | 60 | |
| `pink_textbook` | -4.5 | 45 | 2000 / 2 | 15 | |
| `pink_deep` | -13.5 | 60 | 1000 / 3 | 25 | |
| `pink_warm_432` | -8.5 | 80 | none | 60 | 432 Hz, +2.5 dB, Q 1 |
| `brown_standard` | -12.5 | 100 | 2000 / 2 | 8 | |
| `brown_abyss` | -16.5 | 60 | 1000 / 3 | 40 | |

Notes:

- ‡ LUFS clamped up to -18 from an abnormally quiet source master
  (white_velvet -27, brown_lounge -28).
- § LUFS set below the source's because the true-peak ceiling caps these
  high-crest spectra (`LUFS_ACHIEVABLE` in `mine_presets.py`):
  pink_thick -13.0 -> -13.7, brown_analog -20.0 -> -21.7. Until v6
  brown_analog also carried `render_lufs_offset` +0.7; with the standard
  K-weighting its file measures -21.7 without one.
- white_rumble's -12.96 target is above what the ceiling allows: every
  render is held below it and says so in `render_warning` (about -13.7 at
  5 min, about -14.6 for renders over 20 min). pink_textbook is held about
  0.2 LU below its -14.0 on renders over 20 min. No other preset is held.
- pink_deep's high band is -0.44: what a fully out-of-phase top measures on
  a curve that steep (the cluster's -0.8 is unreachable there).
- Stored corrections exist (in `corrections.json`) for pink_classic_deep,
  pink_cradle, pink_static_bed, pink_thick, brown_healing and brown_lounge.

Loudness policy for mined and custom presets (`clamp_preset_lufs`): carry
the source LUFS, except sources below -22 LUFS are clamped to -18 (mastering
accidents) and nothing ships above -12.5.

### Custom presets

`presets_custom.json` (next to `presets.py`, merged into `PRESETS` at
import) holds user-saved band-curve presets. Snapshot a match target:

```bash
python app.py --match analysis.json --match-file "substring" --save-preset brown_myfind [--family brown]
```

- Requires `--match` (else exit 2). It saves and exits 0 **without
  rendering**.
- The id must match `[a-z][a-z0-9_]*` and cannot shadow a built-in;
  re-saving an existing custom id overwrites it silently.
- Stored: `bands`, `family`, `lufs` (the match target's, through
  `clamp_preset_lufs`; `--lufs` is ignored), `correlation`,
  `correlation_bands`, `measured_slope`.
- Family (used by `--vary`): `--family`, else the id prefix if it names a
  family, else inferred from the target slope via the family envelopes.
- Every entry must have `bands`. A custom preset has the same fingerprint
  as the match target it came from, so they share a stored correction.
- Custom presets appear in `--list-presets` and the web dropdown (re-read
  on each request).

## Variation mode (`--vary`)

`--vary <0-1>` (presets only, built-in and custom) lets the seed perturb the
spectral target itself, so N renders of one preset are N measurably
distinct products, each inside the envelope of what succeeds in the corpus.

- `sample_variation(preset_id, seed, vary, corrections=None)` in
  `variation.py` is a pure function returning `(curve_fn, lufs, corr,
  corr_bands)`: the target is reconstructable without rendering.
- Draws come from a separate SHA-256 sub-stream of
  `"<base_seed>|vary|<preset_id>"` ("vary" is the literal word). The draws
  do not depend on the amount: for one seed, changing `--vary` rescales the
  same perturbation (before clamps).
- Perturbation (bounds at vary = 1, scaled linearly):
  - tilt +-2 dB/oct pivoting at 1 kHz;
  - low and HF shelf shifts +-1/3 octave as gain ramps: low = local
    100-250 Hz slope x shift, full at <= 40 Hz fading to 0 at 250 Hz; HF =
    local 2-8 kHz slope x shift, 0 at 2 kHz rising to full at 8 kHz;
  - 2-3 log-frequency Gaussian ripples, amplitude <= +-1.5 dB (only the
    amplitude scales with vary), Q 0.7-1.2 (sigma = 0.5/Q octaves),
    centers 60 Hz-6 kHz;
  - LUFS +-1.5, clamped to the family envelope widened to include the
    preset's own LUFS (so pink_cradle, brown_layered and brown_analog can
    sit below -21, down to their own LUFS); `render_lufs_offset` still
    applies;
  - per-band rho +-0.15, clamped to [-1, 1]. Broadband rho is derived from
    the per-band targets by energy weighting when per-band structure exists
    (so it shifts slightly at any vary > 0, e.g. brown_depths 0.869 ->
    0.840); otherwise it is sampled +-0.15 and clamped to the family's
    broadband-rho envelope (not widened - white_classic at 0.0 can only
    get more correlated).
- Slope envelope: the tilt is clamped so the predicted fitted slope stays
  inside the family's corpus slope bounds, widened to include the preset's
  own predicted slope (first-order clamp plus up to 3 refinement
  iterations; best-effort, not re-checked after the last step). All 24
  built-ins sit inside their family's bounds, so the widening only matters
  for a custom preset filed under a family it does not resemble: it is
  varied around its own slope instead of being dragged to the envelope.
  Slope prediction mirrors the analyzer: PSD-domain fit, 40 Hz-16 kHz, 24
  bins/decade, codec-knee backoff.
- Family: the entry's `family` field, else the id prefix, else
  `ValueError`.
- Composition: base preset curve -> stored correction -> perturbation.
  Varied curves have no stored corrections of their own (their fingerprints
  are unique). A varied render's `Correction:` tag records the base
  preset's correction.
- Codec-floor ceilings stay ceilings: perturbation can only push floored
  regions down. The ceiling is a log-f line across each floored run, not
  the base curve itself, so at any vary > 0 a few presets are pulled up to
  ~1 dB below their base near the floor (pink_classic_deep -1.1 dB and
  pink_cradle -0.9 dB around 16.6 kHz; pink_thick, brown_lounge,
  brown_healing about -0.3 dB around 10-13 kHz).
- `envelopes.py` (generated): per family, min/max over the corpus cluster
  representatives of slope, LUFS (floor -21) and broadband rho:
  white slope -11.05..1.54, pink -14.47..-4.46, brown -16.9..-8.62.

Determinism contract:

1. Same preset + seed + vary -> bit-identical file.
2. `--vary 0` or omitted -> the unvaried path (the audio RNG stream is
   untouched; `sample_variation` is not called).
3. `--vary` with `--match` or `--slope` is a CLI error even at 0
   (the engine API rejects only vary > 0 there).
4. Filenames and metadata record the amount and the seed:
   `..._vary30_seed7_...`, `Seed: 7, ..., Vary: 0.30` in `COMMENT`.

Acceptance (historical v4 run with the retired analyzer): 9/9 PASS at vary 0.5
(3 seeds x white_dark / pink_classic_deep / brown_standard), renders
pairwise distinct masters by the deduper's criterion (same master =
50 Hz-8 kHz band RMS <= 1.0 dB after removing the median offset AND
|slope delta| <= 0.3 dB/oct) - see VERIFICATION_REPORT.md.

## Match mode

```bash
python app.py --match <analysis.json> [--match-index N | --match-file <substring>]
```

- The JSON may be one analyzer result or an array. Select by index or by a
  case-insensitive substring of the entry's `file` basename (not both).
  A multi-entry array with no selector, or an ambiguous substring, errors
  with a candidate list; an out-of-range index shows the valid range.
- The target is built from the top-level `third_octave_bands` (relative shape,
  any number of bands), `loudness.lufs_integrated` (absolute level;
  override with `--lufs`), `spectral.slope_db_per_octave` (required; it
  picks the variation family in `--save-preset`) and `stereo_correlation`
  (broadband + low/mid/high; missing keys default to 0.0). The per-band
  values drive the render; the broadband value is only carried into a
  saved preset.
- Bands at or below -90 dBFS are ceilings, never chased (codec/noise floor).
  A band written as `-Infinity` (silent) counts as one; `NaN` or `Infinity`
  is an input error.
- Target name = the entry's `file` basename. The default seed hashes it, so
  two entries with the same basename share a default seed. The default
  output filename uses the noise family (`white_noise_...` unless
  `--noise` is given), not the match name.

- `match.py` only reads analysis files; it never runs an analyzer. A
  missing `loudness`, `spectral` or `third_octave_bands` key is an uncaught
  `KeyError`.

Reading analyzer JSONs: `rolloff_knee_hz` ~2096.8 Hz is a detection-grid
artifact (derive knees from band curves); `noise_type` is `"unknown"` for
most real files (ignore it); BS.1770 sums channel energies (stereo reads
~3 LU above mono - do not compensate).

## Stored corrections

`corrections.json` holds per-curve spectral corrections: `{fingerprint:
{centers, deltas}}`, where deltas are how far a measured render sat from
its target per third-octave band. A render whose (uncorrected) curve
fingerprint is in the store adds the negated deltas to its curve and
records `Correction: <fingerprint>:<hash>` in `COMMENT` (hash = first 8 hex
chars of SHA-256 over the deltas). Six presets have one (see Presets); a
custom preset shares the correction of the match target it was saved from.

The file is read-only data now: the corrections were learned by the retired
verification loop and no code writes them. Deleting or editing an entry
changes that preset's rendered bytes. `BabyNoiseEngineOptimized(...,
corrections=<dict>)` substitutes another store (tests use it).

## Retired: closed-loop verification

The engine used to have `app.py --verify`: render 300 s, run an external
noise-analysis tool, compare bands / LUFS / correlation / slope with the
target, and learn corrections. The tool was retired on purpose and the
verification code was removed (`--verify`, the analyzer configuration,
the comparison and correction-learning in `match.py`,
`engine.analysis_target`). It is not a gap to fill. What remains from it:
`corrections.json`, the analyzer-mirroring correlation calibration and
slope prediction (both shape renders), each preset's `measured_slope`, and
the historical results in `report/` and VERIFICATION_REPORT.md. The code is
recoverable from git history: commit `c82d4ed` is the last one with
`--verify`, and commit `d69d2ee` (v4) also has the analyzer-driven scripts.

### Exit codes (`app.py`)

- 0: rendered, `--list-presets`, or `--save-preset`.
- 1: `MemoryError` or `OSError` (including a missing `--match` file).
- 2: `ValueError` (invalid arguments, bad duration, unknown preset,
  malformed JSON), `--save-preset` without `--match`, `--vary` with
  `--match`/`--slope`, or an option argparse does not know.

## Usage

### Command line

```bash
python app.py                                  # 30 min pink (pink_textbook alias)
python app.py --noise white                    # white_dark alias
python app.py --noise brown --duration '2 hours 30 mins'   # parts are summed
python app.py --preset pink_deep --seed 12345
python app.py --preset brown_standard --vary 0.5 --seed 7   # seeded variation
python app.py --list-presets
python app.py --slope -8 --plateau 100 --lowpass-knee 2000 --lowpass-order 4 \
    --band-boost 432:2.5:1 --correlation 0.3
python app.py --match competitor.json --match-file "432hz" --lufs -14
```

- Duration: one or more `<number> <unit>` parts, summed; units
  `h/hr/hrs/hour/hours`, `m/min/mins/minute/minutes`,
  `s/sec/secs/second/seconds` (e.g. `'90s'`, `'1.5 hours'`). CLI default
  `'30 mins'`; 15 s minimum, 12 h maximum.
- Default output name: `<name>_noise_<duration, spaces -> _>[_vary<NN>]_seed<N>_optimized.flac`
  in the current directory, where `<name>` is the preset id in preset mode
  and the noise family (`--noise`, default `white`) in match and spec mode.
  The seed in the name keeps renders that differ only by seed apart.
  `-o` sets the name/path (`.flac` is appended if missing).

### Web interface

```bash
python web_app.py   # Flask dev server, http://127.0.0.1:5000 (FLASK_DEBUG=1 for debug)
```

UI controls: White/Pink/Brown cards (the aliases; Pink selected at load),
a preset dropdown grouped by family (picking one clears the card, and vice
versa), a Variation slider 0-100 % (step 5, only with a preset), a stereo
correlation slider -1..1 with an "Auto" checkbox (Auto = the preset's own
targets; a manual value clears per-band targets), a duration slider
1-720 min with 15 min/30 min/1 h/2 h/8 h buttons, and a seed field with a
Random button. Progress streams over Server-Sent Events (falls back to
polling); the download card shows `render_warning`. The page loads Tailwind
and Google Fonts from CDNs.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | The UI |
| `/presets` | GET | `{id: description}`; re-reads custom presets |
| `/generate` | POST | JSON `preset`, `noise_type`, `duration` (min, 1-720), `seed`, `correlation` (null = Auto), `vary`; starts a render thread; 400 on bad input, 429 when 2 renders are already running |
| `/progress/<task_id>` | GET | Task JSON (progress, status, filename, error, warning) |
| `/progress-stream/<task_id>` | GET | SSE, one event every 0.5 s |
| `/download/<filename>` | GET | Sends a finished `.flac` from `outputs/` (basename only; anything else, including an in-progress `.flac.part`, is 404) |
| `/cleanup` | POST | Needs `X-Admin-Token` = `CLEANUP_TOKEN` env var (disabled if unset; compared in constant time); deletes `outputs/` files older than 1 h and finished tasks older than 1 h (pending or running tasks are kept) |

- No LUFS, match, spec, per-band correlation or save-preset on the web.
- A missing seed (empty or `'random'`) is **random**, not the CLI's
  deterministic default. A given seed is masked to 31 bits
  (`& 0x7FFFFFFF`) exactly as the engine does, so the response, the
  filename and the metadata show the same value.
- The download card describes the finished task (its preset/family and
  duration), not the current form values.
- Output: `outputs/<preset or family>_<N>min[_vary<NN>]_seed<seed>_<YYYYmmdd_HHMMSS>_<task id, first 8 hex>.flac`.
  The task id part keeps two identical requests started in the same second
  from writing the same file.
- Tasks live in memory (lost on restart); finished tasks are reaped after
  1 h on the next `/generate`. Render errors show only "Generation failed
  unexpectedly"; the traceback goes to the server log.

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

Constructor defaults: `noise_type='white'`, `duration_str='1 hour'`,
`peak_limit_dbfs=-1.0`. `render_noise(...)` builds an engine and renders
with the default filename; `main_optimized(...)` does the same but returns
None instead of raising on invalid input.

## Tests

```bash
.venv/Scripts/python -m unittest test_engine -v
```

115 tests in 32 classes; file I/O goes to temp directories. Covered:
SpectrumSpec curves and rejection of values that give a non-finite curve,
`curve_from_bands` (round trip, floor caps, too few bands, corrections,
silent and non-numeric bands),
the infrasonic high-pass, codec-floor ceilings, |H|^4 analyzer band
weights, chunk-seam continuity, determinism (identical bytes per seed),
noise-family aliases (and TypeError for removed kwargs), correlation
targeting (broadband, mono, wide, per-band, negative per-band) and override
semantics, blend power preservation, calibration reporting, band-curve and
custom presets (LUFS clamp, save/load, id validation, refresh), the
deduper criterion, `--vary` (incl. custom presets), `render_lufs_offset`
composition, match JSON parsing, stored corrections (applied from the
given store; every shipped entry belongs to a preset), the limiter
(true-peak ceiling, attack and release times, block-split independence),
fades and minimum duration, the LUFS meter (hop count, K-weighting against
BS.1770 reference tones, non-48 kHz error), loudness reporting, duration
parsing, the CLI exit codes and file contract (seed in name and metadata,
exact length, no partial files, unprintable match names), and the web app through Flask's test client with the
render thread stubbed: request validation, seed masking, the 429 limit,
the worker's filename (unique per task)/warning/error handling, progress + SSE, preset
listing, download filtering and `/cleanup`. Also `mine_presets` corpus
lookup. The browser-side JavaScript is untested.

The analyzer-driven dev scripts (`tune_presets.py`, `final_verification.py`,
`vary_acceptance_run.py`, the `verify.py` wrapper) and `sub20_check.py` were
removed earlier; they live on in git history (commit `d69d2ee`) and their
results in `report/` and VERIFICATION_REPORT.md.

## Dependencies

`requirements.txt`: numpy==2.4.1, scipy==1.17.0, soundfile==0.13.1,
mutagen==1.47.0 (exact pins), flask>=2.3.0. These numpy/scipy versions need
**Python >= 3.11**; the venv runs 3.14.2. mutagen is optional at runtime
(metadata only). No other imports.

`mine_presets.py` reads the corpus - `white_noise_analysis.json`,
`pink_noise_analysis.json`, `brown_noise_analysis.json` - from
`--corpus-dir`, else `$NOISE_CORPUS_DIR`, else `~/Downloads`; a missing
file is a clear error (exit 2). The corpus JSONs are not in the repo.
With no flag it writes `report/catalog_mining.md`; `--emit-presets` /
`--emit-envelopes` print to stdout (paste the presets between the
`# >>> mined presets` / `# <<< mined presets` markers in `presets.py`;
redirect the envelopes into `envelopes.py`).

## Reproducibility

- Same parameters + same seed = bit-identical file. This assumes the
  `requirements.txt` pins (numpy, scipy, soundfile and mutagen determine
  the RNG stream, FFT rounding and FLAC bytes), the same `corrections.json`,
  and mutagen installed (tags are part of the bytes). No wall-clock value
  is written into the file.
- Default seeds are SHA-256-derived (cross-platform, PYTHONHASHSEED
  independent); explicit seeds are used as given. Web renders get a random
  seed unless one is typed.
- The spectral shaper is pure numpy/scipy FFT math - fully deterministic.
- Render versions: v3 is commit `473245a`, v4 is commit `d69d2ee` (the
  `render-v3` / `render-v4` tags exist only in the original local clone,
  not on GitHub), v5 is commit `6b81cce`. The FLAC `ENCODER` tag records
  the version ("AudioEngine v6.0"):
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
  - **v6 differs from v5 for the same seed**: the loudness meter uses the
    BS.1770-4 K-weighting coefficients (v5's constants were close but not
    the standard's, so files sat between 0.27 LU below and 0.34 LU above
    their target on a standard meter); the limiter releases in 50 ms
    (v5 recovered with the 0.5 ms attack coefficient); brown_analog lost
    its `render_lufs_offset`. Checked with ffmpeg's BS.1770 meter on 300 s
    renders of all 24 presets (seed 7): every v6 file reads 0.03 LU below
    its target and peaks at or below -1.00 dBTP, except white_rumble, which
    the ceiling holds 0.7 LU below target in both versions.

## Known gaps

- `mine_presets.py` needs the three corpus JSONs, which are not in the repo.
- Web: nothing deletes `outputs/` files unless `CLEANUP_TOKEN` is set and
  `/cleanup` is called. The server is Flask's development server.
- `.claude/settings.local.json` is committed.
