#!/usr/bin/env python3
"""
Match mode and closed-loop verification for AudioEngine.

- ``load_match_target`` parses an analyzer JSON (single result object or an
  array, selected by index or filename substring) into a ``MatchTarget``.
- ``run_analyzer`` shells out to the read-only noise-analysis tool.
- ``verify_engine_kwargs`` renders a 300 s test file for any engine
  configuration, analyzes it, reports per-band / slope / LUFS / correlation
  deltas against the target, and - if bands are out of tolerance - applies a
  correction pass (stored in corrections.json so future renders of the same
  target pass first try).
"""

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np

from spectrum import (THIRD_OCTAVE_CENTERS, FLOOR_DB, curve_from_bands,
                      curve_fingerprint, load_corrections, save_corrections)

_ANALYZER_DIR = r"C:\Users\alexa\Desktop\noise-analysis"
ANALYZER_PY = os.environ.get(
    'NOISE_ANALYSIS_PY', os.path.join(_ANALYZER_DIR, '.venv', 'Scripts', 'python.exe'))
ANALYZER_SCRIPT = os.environ.get(
    'NOISE_ANALYSIS_SCRIPT', os.path.join(_ANALYZER_DIR, 'analysis.py'))

VERIFY_DURATION_S = 300
VERIFY_SEED = 424242

# Acceptance tolerances
BAND_TOL_DB = 1.5        # 50 Hz - 8 kHz
BAND_TOL_EDGES_DB = 3.0  # 20-40 Hz and 10-20 kHz
LUFS_TOL = 0.5
CORR_TOL = 0.1
SLOPE_TOL = 0.5

MAX_CORRECTION_PASSES = 2


@dataclass
class MatchTarget:
    """A measured spectrum to reproduce."""
    name: str
    curve_fn: object          # callable(freqs) -> dB, 0 dB @ 1 kHz
    lufs: float
    correlation: float        # broadband rho
    correlation_bands: tuple  # (low, mid, high)
    slope: float
    source_bands: list        # absolute (center_hz, level_dbfs) for reporting


def target_from_result(result):
    """Build a MatchTarget from one analyzer result object."""
    corr = result.get('stereo_correlation') or {}
    lufs = result['loudness']['lufs_integrated']
    bands = [(b['center_hz'], b['level_dbfs']) for b in result['third_octave_bands']]
    return MatchTarget(
        name=os.path.basename(result.get('file', '<unnamed>')),
        curve_fn=curve_from_bands(result['third_octave_bands']),
        lufs=float(lufs),
        correlation=float(corr.get('broadband', 0.0)),
        correlation_bands=(float(corr.get('low', 0.0)),
                           float(corr.get('mid', 0.0)),
                           float(corr.get('high', 0.0))),
        slope=float(result['spectral']['slope_db_per_octave']),
        source_bands=bands,
    )


def load_match_target(path, index=None, substring=None):
    """Parse an analyzer JSON into a MatchTarget.

    The JSON may be a single result object or an array; arrays are selected
    by --match-index or --match-file substring. Ambiguous substrings raise an
    error listing the candidates.
    """
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)

    if isinstance(data, dict):
        results = [data]
    elif isinstance(data, list):
        results = data
    else:
        raise ValueError(f"Unsupported JSON structure in {path}")

    if not results:
        raise ValueError(f"No analysis results in {path}")

    if index is not None and substring is not None:
        raise ValueError("Use --match-index or --match-file, not both")

    if index is not None:
        if not (0 <= index < len(results)):
            raise ValueError(f"--match-index {index} out of range (0..{len(results) - 1})")
        chosen = results[index]
    elif substring is not None:
        matches = [r for r in results
                   if substring.lower() in os.path.basename(r.get('file', '')).lower()]
        if not matches:
            raise ValueError(f"No file in {path} matches {substring!r}")
        if len(matches) > 1:
            cands = '\n'.join(f"  [{results.index(m)}] {m.get('file', '?')}" for m in matches)
            raise ValueError(
                f"Substring {substring!r} matches {len(matches)} files; refine or use "
                f"--match-index:\n{cands}")
        chosen = matches[0]
    else:
        if len(results) > 1:
            cands = '\n'.join(f"  [{i}] {r.get('file', '?')}" for i, r in enumerate(results))
            raise ValueError(
                f"{path} contains {len(results)} results; select with --match-index or "
                f"--match-file:\n{cands}")
        chosen = results[0]

    return target_from_result(chosen)


def run_analyzer(flac_path):
    """Run the noise-analysis tool on a file; returns the first result dict."""
    r = subprocess.run([ANALYZER_PY, ANALYZER_SCRIPT, flac_path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Analyzer failed on {flac_path}: {r.stderr.strip()}")
    data = json.loads(r.stdout)
    return data[0] if isinstance(data, list) else data


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _band_tol(center_hz):
    if 50.0 <= center_hz <= 8000.0:
        return BAND_TOL_DB
    return BAND_TOL_EDGES_DB


# Below this aligned absolute level a target band is unverifiable: it sits at
# or under the 24-bit / limiter modulation noise floor of any real render.
HARD_FLOOR_DB = -130.0


def compare_results(expected_bands, measured_bands, lufs_target, lufs_measured,
                    corr_target, corr_measured, slope_target=None, slope_measured=None,
                    lufs_tol=LUFS_TOL):
    """Compare measured analyzer output against target band levels.

    expected_bands / measured_bands: lists of (center_hz, level_dbfs).
    The band comparison is shape-based: a single broadband offset (median
    delta over 50 Hz - 8 kHz) is removed, since absolute level is governed
    by the LUFS check. Bands whose aligned absolute target level is at or
    below FLOOR_DB are codec/noise floor: checked as ceilings only ("at most
    this level"), and ceilings below HARD_FLOOR_DB are clamped to it (a
    render physically cannot go below its own quantization noise floor).
    """
    exp = {c: l for c, l in expected_bands}
    meas = {c: l for c, l in measured_bands}
    centers = [c for c in exp if c in meas]

    raw = {c: meas[c] - exp[c] for c in centers}
    mid_band = [c for c in centers if 50.0 <= c <= 8000.0 and exp[c] > FLOOR_DB]
    offset = float(np.median([raw[c] for c in mid_band])) if mid_band else 0.0
    # Recompute the offset excluding bands that are floored once aligned
    mid_band2 = [c for c in mid_band if exp[c] + offset > FLOOR_DB]
    if mid_band2:
        offset = float(np.median([raw[c] for c in mid_band2]))

    rows = []
    bands_ok = True
    for c in centers:
        delta = raw[c] - offset
        tol = _band_tol(c)
        aligned = exp[c] + offset  # aligned absolute target level
        if aligned <= FLOOR_DB:
            # Codec/noise floor: ceiling check only, don't chase it
            ok = meas[c] <= max(aligned, HARD_FLOOR_DB) + tol
            note = 'floor(cap)'
        else:
            ok = abs(delta) <= tol
            note = ''
        bands_ok &= ok
        rows.append({'center_hz': c, 'target': exp[c], 'measured': meas[c],
                     'delta': delta, 'tol': tol, 'ok': bool(ok), 'note': note})

    lufs_delta = lufs_measured - lufs_target if lufs_target is not None else None
    lufs_ok = lufs_delta is None or abs(lufs_delta) <= lufs_tol

    corr_delta = None
    corr_ok = True
    if corr_target is not None and corr_measured is not None:
        corr_delta = corr_measured - corr_target
        corr_ok = abs(corr_delta) <= CORR_TOL

    slope_delta = None
    slope_ok = True
    if slope_target is not None and slope_measured is not None:
        slope_delta = slope_measured - slope_target
        slope_ok = abs(slope_delta) <= SLOPE_TOL

    return {
        'rows': rows,
        'offset_db': offset,
        'bands_ok': bool(bands_ok),
        'lufs_delta': lufs_delta,
        'lufs_ok': bool(lufs_ok),
        'corr_delta': corr_delta,
        'corr_ok': bool(corr_ok),
        'slope_delta': slope_delta,
        'slope_ok': bool(slope_ok),
        'ok': bool(bands_ok and lufs_ok and corr_ok and slope_ok),
    }


def format_report(title, report, corr_bands_target=None, corr_bands_measured=None):
    """Render a comparison report as a text table."""
    lines = [f"=== {title} ===",
             f"{'band Hz':>9} {'target':>8} {'measured':>9} {'delta':>7} {'tol':>5}  ok"]
    for r in report['rows']:
        flag = 'OK ' if r['ok'] else 'FAIL'
        note = f" {r['note']}" if r['note'] else ''
        lines.append(f"{r['center_hz']:9.1f} {r['target']:8.1f} {r['measured']:9.1f} "
                     f"{r['delta']:+7.2f} {r['tol']:5.1f}  {flag}{note}")
    lines.append(f"broadband level offset (50Hz-8k median): {report['offset_db']:+.2f} dB")
    if report['lufs_delta'] is not None:
        lines.append(f"LUFS delta: {report['lufs_delta']:+.2f} "
                     f"({'OK' if report['lufs_ok'] else 'FAIL'})")
    if report['corr_delta'] is not None:
        lines.append(f"broadband correlation delta: {report['corr_delta']:+.3f} "
                     f"({'OK' if report['corr_ok'] else 'FAIL'})")
    if corr_bands_target is not None and corr_bands_measured is not None:
        names = ('low', 'mid', 'high')
        parts = [f"{n} {m:+.2f}/{t:+.2f}"
                 for n, t, m in zip(names, corr_bands_target, corr_bands_measured)]
        lines.append("band correlations (measured/target): " + ', '.join(parts))
    if report['slope_delta'] is not None:
        lines.append(f"slope delta: {report['slope_delta']:+.2f} dB/oct "
                     f"({'OK' if report['slope_ok'] else 'FAIL'})")
    lines.append(f"RESULT: {'PASS' if report['ok'] else 'FAIL'}")
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Closed-loop verification
# ---------------------------------------------------------------------------

def _expectations(engine, engine_kwargs):
    """Build (expected_bands, lufs, corr, corr_bands, slope, lufs_tol) for an engine."""
    corr = engine.correlation
    corr_bands = engine.correlation_bands
    if corr_bands is None:
        corr_bands = (corr, corr, corr)

    if engine.mode == 'match':
        target = engine_kwargs['match_target']
        return (target.source_bands, engine.target_lufs, target.correlation,
                target.correlation_bands, target.slope, LUFS_TOL)
    if engine.mode == 'preset':
        from presets import PRESETS
        pdef = PRESETS[engine.preset_id]
        # Presets are tuned so the *render* measures this slope (the nominal
        # spec slope is steeper where a plateau dilutes the analyzer's fit
        # range), so the slope check is always enforced for presets.
        slope = pdef.get('measured_slope')
        if getattr(engine, 'vary', 0.0) > 0:
            # Varied render: the target is the sampled variation itself,
            # reconstructed without rendering. The slope gate checks the
            # predicted fit of the sampled curve (analyzer fit range).
            from variation import sample_variation, predict_fitted_slope
            curve_fn, s_lufs, _c, _cb, exp_bands = sample_variation(
                engine.preset_id, engine.base_seed, engine.vary)
            lufs_exp = engine_kwargs.get('target_lufs')
            if lufs_exp is None:
                lufs_exp = s_lufs
            return (exp_bands, lufs_exp, corr, corr_bands,
                    predict_fitted_slope(curve_fn), LUFS_TOL)
        if 'bands' in pdef:
            # Band-curve preset: the source measurement is the target,
            # exactly as in match mode. The LUFS gate checks the preset's
            # analyzer-facing 'lufs' (an explicit --lufs override wins);
            # engine.target_lufs may differ by render_lufs_offset.
            lufs_exp = engine_kwargs.get('target_lufs')
            if lufs_exp is None:
                lufs_exp = pdef['lufs']
            bands = [(float(c), float(l)) for c, l in pdef['bands']]
            return (bands, lufs_exp, corr, corr_bands, slope, LUFS_TOL)
        spec = pdef['spec']
    else:  # spec
        spec = engine_kwargs['spec']
        slope = None
    centers = np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64)
    # Expected band-integrated levels = PSD response + bandwidth tilt
    levels = spec.gain_db(centers, engine.sample_rate) + 10.0 * np.log10(centers / 1000.0)
    bands = list(zip(centers.tolist(), levels.tolist()))
    # For raw spec mode, the fitted-slope check is only meaningful for a
    # clean power law
    if slope is None and spec.lowpass_knee_hz is None and not spec.band_boosts:
        slope = spec.slope_db_per_octave
    return (bands, engine.target_lufs, corr, corr_bands, slope, LUFS_TOL)


def _render(engine, path):
    engine.generate_and_save_optimized(path)


def verify_engine_kwargs(out_dir='outputs', **engine_kwargs):
    """Closed-loop verification for any engine configuration.

    Renders a 300 s test file, analyzes it, prints the comparison table, and
    applies up to MAX_CORRECTION_PASSES spectral corrections (persisted in
    corrections.json) if the band shape is out of tolerance.
    Returns the final comparison report dict.
    """
    from app import BabyNoiseEngineOptimized, CORRECTIONS_PATH

    os.makedirs(out_dir, exist_ok=True)
    kwargs = dict(engine_kwargs)
    kwargs['duration_str'] = f'{VERIFY_DURATION_S} sec'
    if kwargs.get('seed') is None:
        kwargs['seed'] = VERIFY_SEED

    engine = BabyNoiseEngineOptimized(**kwargs)
    expected_bands, lufs_t, corr_t, corr_bands_t, slope_t, lufs_tol = \
        _expectations(engine, engine_kwargs)
    fp = engine.curve_fingerprint
    title = f"verify {engine.mode}" + \
        (f" {engine.match_name}" if engine.mode == 'match' else
         f" {engine.preset_id}" if engine.mode == 'preset' else ' spec')
    if getattr(engine, 'vary', 0.0) > 0:
        title += f" vary={engine.vary:.2f} seed={engine.base_seed}"

    flac_path = os.path.join(out_dir, f'verify_{fp}.flac')
    report = None

    for attempt in range(1 + MAX_CORRECTION_PASSES):
        if attempt > 0:
            # Rebuild the engine so it picks up the newly stored correction
            engine = BabyNoiseEngineOptimized(**kwargs)
        print(f"\n--- verification render (attempt {attempt + 1}) ---")
        _render(engine, flac_path)
        analysis = run_analyzer(flac_path)

        measured_bands = [(b['center_hz'], b['level_dbfs'])
                          for b in analysis['third_octave_bands']]
        corr_m = analysis.get('stereo_correlation') or {}
        report = compare_results(
            expected_bands, measured_bands,
            lufs_t, analysis['loudness']['lufs_integrated'],
            corr_t, corr_m.get('broadband'),
            slope_t, analysis['spectral']['slope_db_per_octave'],
            lufs_tol=lufs_tol)
        print(format_report(
            title, report,
            corr_bands_target=corr_bands_t,
            corr_bands_measured=(corr_m.get('low'), corr_m.get('mid'), corr_m.get('high'))))

        if report['ok'] or attempt >= MAX_CORRECTION_PASSES:
            break
        if getattr(engine, 'vary', 0.0) > 0:
            # Varied curves get no stored corrections (their fingerprints are
            # unique; storing would grow corrections.json unboundedly). A band
            # failure here is a composition bug, not something to patch.
            print("varied render failed; no correction pass for varied curves")
            break
        if not report['bands_ok']:
            # Compose with any correction already stored for this curve
            store = load_corrections(CORRECTIONS_PATH)
            old = store.get(fp, {}).get('deltas', [0.0] * len(report['rows']))
            deltas = []
            for r, o in zip(report['rows'], old):
                if r['note']:  # floored band: only correct ceiling violations
                    aligned = r['target'] + report['offset_db']
                    excess = max(0.0, r['measured'] - max(aligned, HARD_FLOOR_DB))
                    deltas.append(o + excess)
                else:
                    deltas.append(o + r['delta'])
            store[fp] = {'centers': [r['center_hz'] for r in report['rows']],
                         'deltas': deltas}
            save_corrections(CORRECTIONS_PATH, store)
            print(f"stored correction for {fp}; re-rendering")
        else:
            # Bands pass but LUFS/correlation/slope failed - no spectral
            # correction will fix that; stop iterating.
            break

    return report
