#!/usr/bin/env python3
"""
Match mode for AudioEngine: turn a measured analysis into a render target.

``load_match_target`` parses an analyzer JSON (a single result object or an
array, selected by index or filename substring) into a ``MatchTarget`` - the
gain curve, loudness and stereo correlation the engine reproduces. The same
target can be snapshotted into the preset catalog (``--save-preset``).

This module only reads analysis files. The analyzer that produced them, and
the closed-loop verification that used to live here, are retired.
"""

import json
import os
from dataclasses import dataclass

from spectrum import curve_from_bands


@dataclass
class MatchTarget:
    """A measured spectrum to reproduce."""
    name: str
    curve_fn: object          # callable(freqs) -> dB, 0 dB @ 1 kHz
    lufs: float
    correlation: float        # broadband rho
    correlation_bands: tuple  # (low, mid, high)
    slope: float              # measured fitted slope (dB/oct); picks the
                              # variation family in --save-preset
    source_bands: list        # absolute (center_hz, level_dbfs), as measured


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
