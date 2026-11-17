# AudioEngine Parametric Upgrade — Verification Report

Date: 2026-08-12. All numbers produced by `final_verification.py` (300 s
renders, analyzed with the read-only `noise-analysis` tool; full per-band
tables in `report/*.txt`, machine-readable summary in `report/summary.json`).

## Acceptance criteria

- 1/3-octave bands 50 Hz–8 kHz within ±1.5 dB of target; 20–40 Hz and
  10–20 kHz within ±3 dB. Source bands below −90 dBFS are codec/noise floor:
  ceiling-only checks ("at most this level"), clamped at −130 dBFS (the
  24-bit render floor).
- LUFS ±0.5 LU (legacy brown: ±1.0 — crest-factor differences shift where
  the true-peak ceiling lands it).
- Broadband stereo correlation ±0.1; fitted slope ±0.5 dB/oct.

## Legacy regression gate (vs pre-refactor baselines)

> **Note (2026-08-12): retired.** Legacy mode was removed together with the
> audience/texture/profile/brown-variant concepts; bare noise types are now
> aliases for presets. The legacy gate below is kept as a historical record —
> the baselines and `legacy_curves.py` it references live on in git history.

Baselines captured before refactoring (`baselines/`, 300 s renders of the old
engine). The new engine reproduces them from measured 1/3-octave curves.

| Config | max band Δ 50 Hz–8k | max band Δ edges | LUFS Δ | ρ Δ | slope Δ | result |
|---|---|---|---|---|---|---|
| white baby standard | 1.12 | 2.43 | +0.02 | +0.001 | +0.15 | PASS |
| white baby classic | 1.22 | 0.48 | +0.01 | 0.000 | +0.17 | PASS |
| white baby tinnitus | 1.20 | 0.46 | 0.00 | 0.000 | +0.17 | PASS |
| white adult standard | 1.15 | 1.22 | +0.01 | 0.000 | +0.13 | PASS |
| white adult classic | 1.12 | 0.48 | +0.01 | 0.000 | +0.36 | PASS |
| white adult tinnitus | 1.12 | 0.48 | +0.01 | 0.000 | +0.17 | PASS |
| pink baby | 0.55 | 0.74 | −0.13 | +0.003 | +0.27 | PASS |
| pink adult | 0.52 | 0.71 | −0.01 | +0.002 | +0.25 | PASS |
| brown classic baby | 0.50 | 0.70 | +0.11 | −0.008 | +0.05 | PASS |
| brown classic adult | 0.47 | 0.49 | +0.05 | −0.007 | +0.07 | PASS |
| brown deep baby | 0.40 | 0.57 | +0.54 | −0.008 | +0.04 | PASS |
| brown deep adult | 0.42 | 0.51 | +0.71 | −0.008 | +0.09 | PASS |

## Preset gate (render vs preset target curve)

Presets were tuned with the analyzer in the loop (`tune_presets.py`) so the
*render* measures like the competitor cluster it is named after: the nominal
spec slope is steeper than the measured slope where a plateau dilutes the
analyzer's 42–1599 Hz fit range. The slope column shows target (the cluster's
median measured slope) vs measured delta - enforced for every preset.

| Preset | slope target / Δ | centroid target / measured | max band Δ 50 Hz–8k | edges | LUFS Δ | ρ Δ | result |
|---|---|---|---|---|---|---|---|
| white_classic | -1.2 / -0.03 | 520 / 752 | 0.32 | 0.37 | -0.03 | +0.001 | PASS |
| white_dark | -8.1 / -0.04 | 150 / 119 | 0.44 | 0.28 | +0.06 | -0.001 | PASS |
| pink_textbook | -4.6 / -0.03 | 240 / 249 | 0.16 | 0.17 | -0.05 | +0.002 | PASS |
| pink_deep | -14.2 / +0.03 | 91 / 58 | 0.61 | 0.19 | +0.16 | +0.004 | PASS |
| pink_warm_432 | -6.8 / -0.01 | 167 / 152 | 0.38 | 0.33 | +0.01 | 0.000 | PASS |
| brown_standard | -10.8 / +0.05 | 68 / 85 | 0.68 | 0.11 | +0.07 | 0.000 | PASS |
| brown_abyss | -16.9 / -0.09 | 60 / 59 | 0.06 | 0.02 | +0.22 | +0.006 | PASS (stored correction) |

(Audit follow-up: the first preset revision verified renders only against
each preset's own target curve, and white_dark measured -4.9 dB/oct vs its
cluster's -8.0. Retuned with analyzer-in-loop grid search; slope is now an
enforced acceptance criterion for presets via `measured_slope`.)

## Catalog expansion (2026-08-12) — mined band-curve presets

`mine_presets.py` clustered the 32 corpus analyses into distinct masters
(full cluster report: `report/catalog_mining.md`): 17 new presets, each
carrying its source master's measured 1/3-octave bands (band-curve format,
rendered via `curve_from_bands`), source LUFS (with the catalog clamp
policy), source per-band correlation, and fitted slope. Every entry below
passed the closed loop at standard tolerances; "corr." counts stored
correction passes. Per-band tables: `report/preset_<id>.txt`.

| Preset | max band Δ 50 Hz–8k | edges | LUFS Δ | ρ Δ | slope Δ | corr. | result |
|---|---|---|---|---|---|---|---|
| white_airy | 0.29 | 0.80 | −0.07 | +0.001 | −0.01 | 1 | PASS |
| white_balanced | 0.27 | 0.73 | −0.15 | +0.008 | +0.01 | 0 | PASS |
| white_drift | 0.50 | 0.71 | +0.01 | +0.030 | −0.01 | 0 | PASS |
| white_rumble | 1.31 | 1.95 | −0.21 | +0.012 | +0.10 | 0 | PASS |
| white_soft | 1.06 | 0.96 | −0.05 | +0.001 | 0.00 | 0 | PASS |
| white_star | 0.44 | 0.60 | −0.06 | −0.011 | +0.07 | 0 | PASS |
| white_velvet ‡ | 0.36 | 0.75 | −0.23 | −0.001 | −0.07 | 0 | PASS |
| pink_classic_deep | 0.03 | 0.26 | −0.06 | −0.004 | 0.00 | 1 | PASS |
| pink_cradle | 0.36 | 0.26 | −0.17 | −0.005 | −0.07 | 1 | PASS |
| pink_mono | 0.23 | 0.13 | −0.05 | 0.000 | +0.03 | 0 | PASS |
| pink_static_bed | 0.53 | 0.10 | −0.02 | −0.001 | −0.01 | 1 | PASS |
| pink_thick § | 0.66 | 0.07 | −0.03 | +0.005 | +0.08 | 1 | PASS |
| brown_analog § | 0.16 | 0.27 | −0.01 | 0.000 | 0.00 | 0 | PASS |
| brown_depths | 0.22 | 0.61 | −0.18 | −0.027 | −0.06 | 0 | PASS |
| brown_healing | 0.19 | 0.15 | −0.02 | −0.002 | +0.11 | 1 | PASS |
| brown_layered | 0.62 | 0.53 | −0.13 | +0.004 | 0.00 | 0 | PASS |
| brown_lounge ‡ | 0.14 | 0.17 | −0.12 | 0.000 | 0.00 | 1 | PASS |

‡ LUFS clamped up from an abnormally quiet source master (white_velvet
−27.0 → −18, brown_lounge −28.0 → −18; catalog policy: sources below −22
LUFS are mastering accidents).
§ Loudness set to the achievable value: the pass-1 gain safety (true-peak
ceiling) caps these high-crest spectra below the source loudness
(pink_thick −13.0 → −13.7, brown_analog −20.0 → −21.7). brown_analog
additionally carries `render_lufs_offset` +0.7: the analyzer reads this
extreme sub-heavy mono spectrum ~0.7 LU below the engine's internal meter,
so the render targets −21.0 to measure −21.7.

The seven original spec-based presets were re-verified after the
preset-format change — no regression:

| Preset | max band Δ 50 Hz–8k | edges | LUFS Δ | ρ Δ | slope Δ | corr. | result |
|---|---|---|---|---|---|---|---|
| white_classic | 0.32 | 0.37 | −0.03 | +0.001 | −0.03 | 0 | PASS |
| white_dark | 0.44 | 0.28 | +0.06 | −0.001 | −0.04 | 0 | PASS |
| pink_textbook | 0.16 | 0.17 | −0.05 | +0.002 | −0.03 | 0 | PASS |
| pink_deep | 0.61 | 0.19 | +0.16 | +0.004 | +0.03 | 0 | PASS |
| pink_warm_432 | 0.38 | 0.33 | +0.01 | 0.000 | −0.01 | 0 | PASS |
| brown_standard | 0.68 | 0.11 | +0.07 | 0.000 | +0.05 | 0 | PASS |
| brown_abyss | 0.06 | 0.02 | +0.22 | +0.006 | −0.09 | 0 | PASS |

## Variation mode acceptance (2026-08-13) — `--vary 0.5`, 3 seeds × 3 presets

Every render is a 300 s closed-loop verification against the *sampled* target
reconstructed by `sample_variation` (no rendering needed to know the target;
standard tolerances; varied renders get no correction passes). Per-band
tables: `report/vary_<preset>_<seed>.txt`; driver: `vary_acceptance_run.py`.

| Preset | seed | max band Δ 50 Hz–8k | edges | LUFS Δ | ρ Δ | slope Δ | result |
|---|---|---|---|---|---|---|---|
| white_dark | 1 | 0.44 | 0.40 | +0.08 | 0.000 | −0.08 | PASS |
| white_dark | 3 | 0.49 | 0.24 | +0.09 | +0.002 | −0.07 | PASS |
| white_dark | 19 | 0.47 | 0.31 | +0.02 | +0.005 | −0.06 | PASS |
| pink_classic_deep | 1 | 0.15 | 0.20 | −0.06 | −0.055 | 0.00 | PASS |
| pink_classic_deep | 3 | 0.12 | 0.32 | −0.06 | +0.022 | 0.00 | PASS |
| pink_classic_deep | 4 | 0.12 | 1.22 | −0.06 | −0.024 | −0.01 | PASS |
| brown_standard | 1 | 0.62 | 0.20 | +0.06 | −0.001 | −0.01 | PASS |
| brown_standard | 2 | 0.63 | 0.13 | +0.06 | 0.000 | −0.02 | PASS |
| brown_standard | 5 | 0.61 | 0.14 | +0.05 | 0.000 | −0.02 | PASS |

**9/9 PASS, zero correction passes.** Distinctness — pairwise band-curve RMS
(50 Hz–8 kHz, offset-aligned, `mine_presets.band_rms_db`) between the three
measured renders of each preset; all pairs exceed the 1.0 dB same-master
threshold, i.e. the deduper would class them as different masters:

- white_dark: 2.12 / 1.59 / 3.59 dB
- pink_classic_deep: 1.75 / 3.31 / 2.26 dB
- brown_standard: 2.51 / 3.91 / 1.42 dB

Envelope enforcement: `brown_abyss --vary 1.0`, seeds 3/17/42/101/9001 —
sampled fitted slopes −16.90, −16.90, −16.90, −16.90, −16.75, all inside the
brown envelope [−16.90, −8.62] (brown_abyss sits on the envelope floor, so
darkening tilts clamp to the boundary). Property test in `test_engine.py`
covers 20 seeds × 3 edge presets.

Implementation notes found during acceptance: the analyzer's fitted slope is
PSD-domain over 40 Hz–16 kHz with codec-knee backoff — `predict_fitted_slope`
mirrors it exactly (validated within ±0.16 dB/oct against all 24 presets'
measured slopes), and band-curve presets keep their source bands' codec-floor
caps as ceilings under perturbation (perturbation may push a capped region
down, never up).

## Match mode — competitor reproductions

One file per source JSON, `--match` with substring/index selection.

| Source file | max band Δ 50 Hz–8k | edges | LUFS Δ | ρ Δ (broadband) | slope Δ | result |
|---|---|---|---|---|---|---|
| white: "White Noise for Sleep & Relaxation" | 0.32 | 0.70 | −0.03 | +0.004 | +0.02 | PASS |
| pink: "Warm Pink Noise with 432hz Boost • 10 hours" | 0.38 | 0.51 | −0.07 | −0.015 | +0.02 | PASS |
| brown: "The Depths of Brown Noise ｜ 1 hr" | 0.22 | 0.61 | −0.18 | −0.027 | −0.06 | PASS |

Per-band correlation (measured vs target), showing the Phase 4 per-band
blending tracks the analyzer's low/mid/high split:

- match_white: low +0.20/+0.20, mid +0.12/+0.13, high −0.04/−0.02
- match_pink_432: low −0.02/−0.02, mid +0.00/+0.00, high +0.04/+0.04
- match_brown_depths: low +0.84/+0.84, mid +0.71/+0.74, high +0.42/+0.41

Example full band table (`report/match_pink_432.txt`, includes the 432 Hz
signature peak at 400/500 Hz bands):

```
  band Hz   target  measured   delta   tol  ok
    ...
   400.0    -28.9     -29.3   -0.38   1.5  OK
   500.0    -31.1     -31.3   -0.19   1.5  OK
   630.0    -34.9     -34.8   +0.09   1.5  OK
   800.0    -38.3     -38.2   +0.08   1.5  OK
  1000.0    -41.1     -41.1   -0.02   1.5  OK
    ...
  8000.0    -68.4     -68.3   +0.00   1.5  OK
  20000.0   -72.2     -71.8   +0.35   3.0  OK
RESULT: PASS
```

## Invariants confirmed

- 48 kHz / 24-bit / stereo FLAC, 1 min–12 h (unchanged code paths).
- Constant memory: 1 s chunks; spectral shaping is overlap-save FFT
  convolution — chunked output is sample-identical to one-shot processing
  (unit test, max diff 3e-14), so no clicks at seams.
- Deterministic: identical bytes across runs and across processes
  (PYTHONHASHSEED-independent), verified.
- LUFS normalization, true-peak limiter, fades untouched.
- Legacy CLI flags and web UI unchanged in behavior (mapped onto measured
  legacy curves); `stereo_width` maps to correlation ρ = 1 − width, warns.
- Infant/baby behavior preserved: the baby-audience curves (with the infant
  EQ baked in) reproduce the baselines above; amplitude breathing stays
  adult-only.

## v5 changes (not closed-loop verified)

Everything above describes v4 renders. v5 (see CLAUDE.md, Reproducibility)
changes the rendered audio: a power-preserving stereo blend, no limiter
knee, trimmed leading silence, per-preset default seeds and `pink_deep`'s
high-band target. The noise-analysis tool was retired before v5, so v5 was
validated by the unit suite and the engine's own models rather than by a
new analyzer run:

- The blend holds each channel's spectrum on the target curve (worst error
  under 0.01 dB across the catalog; v4 notched up to 3 dB at 4 kHz).
- The six stored corrections were migrated so each corrected preset's
  predicted third-octave levels equal its v4 levels within 0.01 dB. Presets
  without a stored correction lose the crossover notch and so sit closer to
  their targets than the v4 tables show: predicted 4 kHz band +0.7 dB for
  `white_drift`, +0.4 dB for `white_airy`, 0.1 dB or less for the rest.
  `pink_deep`'s 4 kHz band rises about 2.7 dB to its target level; it sits
  near −120 dBFS, under the floor, where the v4 table shows it −1.98 dB low.
- The verifier now also gates per-band correlation and fails any check it
  cannot make; the tables above predate those gates.

## Known limitations

- `pink_deep`'s target curve is too steep above 4 kHz for its original
  high-band correlation target: uncorrelated mid-band energy leaking through
  the analyzer's 4 kHz bandpass skirt dominates the reading, so even a fully
  out-of-phase top measures about −0.44 (the v4 report reads −0.42 against
  the −0.80 target, exactly the engine's own prediction; this is not a
  noise-floor effect as an earlier revision of this note said). From v5 the
  preset's target is −0.44, and the engine warns whenever a correlation
  target is unreachable. Real cluster files keep their HF around −80 dBFS
  where −0.8 is reachable; use match mode on the actual file for that.
- Legacy brown deep lands ~+0.5–0.7 LU above its baseline (−18.0 vs −18.8):
  the FIR-shaped brown has a slightly lower crest factor than the old IIR
  path, so the −1 dBTP ceiling lets it sit marginally louder. Within the
  legacy tolerance.
- Renders matching steep brown/deep targets engage the true-peak limiter
  hard by design (same as the old engine); LUFS then lands where the ceiling
  puts it, as with the reference masters.

## Reproducing this report

```bash
.venv/Scripts/python.exe final_verification.py     # preset + match closed loops, writes report/
.venv/Scripts/python.exe mine_presets.py           # corpus clustering -> report/catalog_mining.md
.venv/Scripts/python.exe tune_presets.py           # preset measured-slope check vs clusters
.venv/Scripts/python.exe vary_acceptance_run.py    # --vary acceptance: 9 renders + distinctness
.venv/Scripts/python.exe -m unittest test_engine   # unit tests
```
