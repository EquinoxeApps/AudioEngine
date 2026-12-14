#!/usr/bin/env python3
"""Mine the competitor analysis JSONs into distinct masters -> preset catalog.

Clusters every analyzed file into masters. Two entries are the same master
when, after removing the median broadband offset, their 1/3-octave curves
agree within BAND_RMS_TOL dB RMS over 50 Hz-8 kHz AND fitted slopes agree
within SLOPE_TOL dB/oct.

Coverage: the seven built-in presets are parametric idealizations whose
nominal bands intentionally deviate from the raw measurements (plateau
dilution, knee smoothing), so coverage is judged against each preset's
SOURCE master (the measured file(s) it was productized from, combined as a
per-band median) with the same RMS/slope criteria, plus broadband rho within
CORR_TOL of the preset's correlation.

Outputs:
  python mine_presets.py                   -> report/catalog_mining.md
  python mine_presets.py --emit-presets    -> Python source (stdout) for the
                                              NEW-cluster preset entries
                                              (spliced into presets.py between
                                              the mined markers)
  python mine_presets.py --emit-envelopes  -> envelopes.py source (stdout)

The corpus is three analyzer JSONs (white/pink/brown_noise_analysis.json),
looked up in --corpus-dir, else $NOISE_CORPUS_DIR, else ~/Downloads.
Read-only on the source JSONs. The pure criteria functions (band_rms_db /
same_master / covered_by_preset) are importable for unit tests.
"""

import json
import os
import sys
from datetime import date

import numpy as np

from presets import PRESETS, preset_target_bands, clamp_preset_lufs

# The competitor corpus: one analyzer JSON per family, by filename.
CORPUS_FILES = {
    'white': 'white_noise_analysis.json',
    'pink': 'pink_noise_analysis.json',
    'brown': 'brown_noise_analysis.json',
}


def corpus_sources(corpus_dir=None):
    """{family: path} of the corpus JSONs. The directory is corpus_dir, else
    $NOISE_CORPUS_DIR, else ~/Downloads (where the analyzer exported them)."""
    directory = (corpus_dir or os.environ.get('NOISE_CORPUS_DIR')
                 or os.path.join(os.path.expanduser('~'), 'Downloads'))
    return {fam: os.path.join(directory, name)
            for fam, name in CORPUS_FILES.items()}

REPORT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'report', 'catalog_mining.md')

BAND_RMS_TOL = 1.0   # dB RMS over 50 Hz - 8 kHz, after offset removal
SLOPE_TOL = 0.3      # dB/oct
CORR_TOL = 0.1       # broadband rho, coverage check only
INBAND_HZ = (50.0, 8000.0)

# The measured file(s) each built-in preset was productized from (filename
# substrings, matched against the corpus). Coverage is judged against the
# per-band median of these measurements, not the preset's nominal spec.
PRESET_SOURCES = {
    'white_classic': ['White Noise Black Screen'],
    'white_dark': ['Star Field', 'White Noise for Sleep & Relaxation',
                   'White Noise to Fall Asleep'],
    'pink_textbook': ['6 Hour Pomodoro'],
    'pink_deep': ['Soothing Deep Pink Noise', 'Thick Pink'],
    'pink_warm_432': ['432hz Boost • 10 hours', '432hz Boost • 12 hours'],
    'brown_standard': ['Academic Brown', 'Study Smarter'],
    'brown_abyss': ['Deep Focus Brown'],
}

# Files that are broken masters, not products: substring -> skip reason.
SKIP = {
    'ADHD⧸ADD Relief': 'band-passed, -33.7 LUFS, slope fit R^2 0.09 - '
                       'a broken master, not a product',
}

# Proposed presets for NEW clusters, keyed by a substring of the cluster's
# representative filename: substring -> (id, one-line description).
# The clustering/coverage itself is data-driven; this is only naming.
PROPOSED = {
    'STUDY POWER': ('white_rumble',
                    'Brown-dark "white" with a strong 40-63 Hz resonant peak '
                    '(measures ~-11.0 dB/oct)'),
    'Studying White Noise': ('white_airy',
                             'Fully wide, dark mids with an HF rise above 10 kHz '
                             '(measures ~-8.8 dB/oct)'),
    'White Noise for Study & Focus': ('white_balanced',
                                      'Halfway between white and pink; the study/focus '
                                      'house sound (measures ~-4.9 dB/oct)'),
    'White Noise to Help with Sleep': ('white_soft',
                                       'Wide and soft, ragged mids, -59 dBFS HF shelf '
                                       '(measures ~-6.5 dB/oct)'),
    'Sleep Sounds Deep White': ('white_velvet',
                                '"Deep white": rising low end into a 250-400 Hz hump '
                                '(measures ~+1.5 dB/oct)'),
    'Star Field': ('white_star',
                   'Dark white with a -70 dBFS HF floor - the "Star Field" master '
                   '(measures ~-8.0 dB/oct)'),
    'White Noise to Fall Asleep': ('white_drift',
                                   'Dark white with a 16-20 kHz air lift, moderately '
                                   'wide (measures ~-8.0 dB/oct)'),
    'PINK NOISE 24 Hours': ('pink_classic_deep',
                            'The big-channel default deep pink (measures ~-9.9 dB/oct)'),
    'Pink Noise 250 Hertz': ('pink_mono',
                             'Mono, textbook-clean power law centered on 250 Hz '
                             '(measures ~-9.2 dB/oct)'),
    'Pink Noise for Baby Sleep': ('pink_cradle',
                                  'Near-mono pink with the low end rolled off below '
                                  '~80 Hz (measures ~-5.7 dB/oct)'),
    'Deep Pink Noise, Black Screen': ('pink_static_bed',
                                      'Flat plateau to 160 Hz, cliff at 200-250 Hz, '
                                      'then a flat -51 dBFS white bed to 20 kHz'),
    'Thick Pink': ('pink_thick',
                   'Very deep, cozy and loud; pink_deep slope family with a thicker '
                   'mid shape (measures ~-14.5 dB/oct)'),
    '10 Hours Healing Brown': ('brown_healing',
                               'Low peak at 31-40 Hz with a 2.5-8 kHz "air" shelf '
                               '(measures ~-12.9 dB/oct)'),
    'Analog Brown Noise Pomodoro': ('brown_analog',
                                    'Mono, textbook-clean power law '
                                    '(measures ~-11.4 dB/oct)'),
    'Deep Layered Brown': ('brown_layered',
                           'Lightest brown: fully wide, flat 20-50 Hz plateau '
                           '(measures ~-8.6 dB/oct)'),
    'The Depths of Brown': ('brown_depths',
                            'Sub-heavy, near-mono, 31.5 Hz peak '
                            '(measures ~-14.4 dB/oct)'),
    'PINK BROWN NOISE LOUNGE': ('brown_lounge',
                                'Mono clean power law, quiet lounge master '
                                '(measures ~-10.7 dB/oct)'),
}


# Post-verification loudness adjustments: id -> dict overriding the emitted
# 'lufs' (+ optional 'render_lufs_offset'), with 'note' appended to the
# description. Two mechanisms, found by the 300 s closed-loop gate:
# - true-peak ceiling: the pass-1 gain safety caps how loud these high-crest
#   spectra can render, below the source master's LUFS.
# - render_lufs_offset: the analyzer reads extreme sub-heavy content ~0.7 LU
#   below the engine's internal meter; the render targets 'lufs' + offset so
#   the analyzer-facing 'lufs' is what the file actually measures.
LUFS_ACHIEVABLE = {
    'brown_analog': {'lufs': -21.7, 'render_lufs_offset': 0.7,
                     'note': 'source master measures -20.0 LUFS; the true-peak '
                             'ceiling lands this high-crest mono spectrum at -21.7, '
                             'rendered +0.7 LU hotter to offset meter bias'},
    'pink_thick': {'lufs': -13.7,
                   'note': 'source master measures -13.0 LUFS; the true-peak '
                           'ceiling lands this deep spectrum at -13.7'},
}


def _pairs(bands):
    """Normalize analyzer bands ([{center_hz, level_dbfs}] or pairs) to tuples."""
    out = []
    for b in bands:
        if isinstance(b, dict):
            out.append((float(b['center_hz']), float(b['level_dbfs'])))
        else:
            out.append((float(b[0]), float(b[1])))
    return out


def band_rms_db(bands_a, bands_b, lo=INBAND_HZ[0], hi=INBAND_HZ[1]):
    """Shape distance between two 1/3-octave profiles: RMS of per-band deltas
    over [lo, hi] Hz after removing the median broadband offset (level is
    governed by the LUFS check, not shape)."""
    a = dict(_pairs(bands_a))
    b = dict(_pairs(bands_b))
    centers = [c for c in a if c in b and lo <= c <= hi]
    if not centers:
        raise ValueError('no shared band centers in range')
    deltas = np.array([a[c] - b[c] for c in centers], dtype=np.float64)
    deltas -= np.median(deltas)
    return float(np.sqrt(np.mean(deltas ** 2)))


def same_master(bands_a, slope_a, bands_b, slope_b,
                rms_tol=BAND_RMS_TOL, slope_tol=SLOPE_TOL):
    """Same-master criterion: band-shape RMS and fitted slope both within tol."""
    return (band_rms_db(bands_a, bands_b) <= rms_tol
            and abs(slope_a - slope_b) <= slope_tol)


def covered_by_preset(bands, slope, corr_bb, ref,
                      rms_tol=BAND_RMS_TOL, slope_tol=SLOPE_TOL, corr_tol=CORR_TOL):
    """Is this master already covered by a preset?

    ref: {'bands': target band pairs, 'slope': reference fitted slope,
          'corr': preset broadband rho}. Same band/slope criteria plus
    broadband rho within corr_tol. Returns (covered, details_dict).
    """
    rms = band_rms_db(bands, ref['bands'])
    slope_d = slope - ref['slope']
    corr_d = corr_bb - ref['corr']
    covered = (rms <= rms_tol and abs(slope_d) <= slope_tol
               and abs(corr_d) <= corr_tol)
    return covered, {'rms': rms, 'slope_delta': slope_d, 'corr_delta': corr_d}


def _load_results(path):
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else [data]


def _summarize(result):
    corr = result.get('stereo_correlation') or {}
    return {
        'file': os.path.basename(result.get('file', '<unnamed>')),
        'bands': _pairs(result['third_octave_bands']),
        'slope': float(result['spectral']['slope_db_per_octave']),
        'lufs': float(result['loudness']['lufs_integrated']),
        'corr_bb': float(corr.get('broadband', 0.0)),
        'corr_bands': (float(corr.get('low', 0.0)), float(corr.get('mid', 0.0)),
                       float(corr.get('high', 0.0))),
    }


def load_corpus(corpus_dir=None):
    """All summaries, as {family: [summary, ...]}."""
    sources = corpus_sources(corpus_dir)
    missing = [path for path in sources.values() if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            "corpus analysis JSON not found: " + ', '.join(missing)
            + " (pass --corpus-dir or set NOISE_CORPUS_DIR)")
    return {fam: [_summarize(r) for r in _load_results(path)]
            for fam, path in sources.items()}


def cluster_family(results):
    """Greedy clustering: each result joins the first cluster whose
    representative (first member) it matches, else starts a new cluster."""
    clusters = []
    for r in results:
        for cl in clusters:
            if same_master(r['bands'], r['slope'],
                           cl['rep']['bands'], cl['rep']['slope']):
                cl['members'].append(r)
                break
        else:
            clusters.append({'rep': r, 'members': [r]})
    return clusters


def median_bands(group):
    """Per-band median profile of a group of summaries."""
    centers = [c for c, _ in group[0]['bands']]
    levels = np.array([[l for _, l in g['bands']] for g in group])
    return list(zip(centers, np.median(levels, axis=0).tolist()))


def preset_source_refs(corpus):
    """{preset_id: {'bands', 'slope', 'corr'}} reference per built-in preset,
    built from the per-band median of its source measurements."""
    flat = [s for fam in ('white', 'pink', 'brown') for s in corpus[fam]]
    refs = {}
    for pid, subs in PRESET_SOURCES.items():
        group = []
        for sub in subs:
            hits = [s for s in flat if sub.lower() in s['file'].lower()]
            group.extend(hits)
        if not group:
            raise KeyError(f'no source files found for {pid}: {subs}')
        refs[pid] = {
            'bands': median_bands(group),
            'slope': float(np.median([g['slope'] for g in group])),
            'corr': float(PRESETS[pid].get('correlation', 0.0)),
        }
    return refs


def verdict(rep, refs):
    """(status, detail, sort_key) for one cluster representative."""
    for sub, reason in SKIP.items():
        if sub.lower() in rep['file'].lower():
            return 'SKIP', reason, 2
    band_match = None  # bands/slope match but rho off -> still a new product
    best = None
    for pid, ref in refs.items():
        cov, det = covered_by_preset(rep['bands'], rep['slope'], rep['corr_bb'], ref)
        if best is None or det['rms'] < best[1]['rms']:
            best = (pid, det)
        if cov:
            return ('COVERED',
                    f"{pid} (vs source master: band RMS {det['rms']:.2f} dB, "
                    f"slope {det['slope_delta']:+.2f}, rho {det['corr_delta']:+.2f})", 0)
        if det['rms'] <= BAND_RMS_TOL and abs(det['slope_delta']) <= SLOPE_TOL:
            band_match = (pid, det)
    proposed = '???'
    for sub, (pid2, _desc) in PROPOSED.items():
        if sub.lower() in rep['file'].lower():
            proposed = pid2
            break
    note = ''
    if band_match is not None:
        pid, det = band_match
        note = (f" [bands/slope match {pid}'s source but rho differs: "
                f"{det['corr_delta']:+.2f}]")
    pid, det = best
    return ('NEW',
            f"{proposed}{note} (nearest preset source {pid}: "
            f"RMS {det['rms']:.2f} dB, slope {det['slope_delta']:+.2f}, "
            f"rho {det['corr_delta']:+.2f})", 1)


def mined_preset_entry(rep):
    """Build the presets.py entry dict for a NEW cluster representative."""
    lufs, note = clamp_preset_lufs(rep['lufs'])
    desc = None
    pid = None
    for sub, (p, d) in PROPOSED.items():
        if sub.lower() in rep['file'].lower():
            pid, desc = p, d
            break
    if desc is None:
        raise KeyError(f"no proposed id/description for {rep['file']!r}")
    if pid in LUFS_ACHIEVABLE:
        adj = LUFS_ACHIEVABLE[pid]
        lufs, note = adj['lufs'], adj['note']
    else:
        adj = {}
    if note:
        desc += f' ({note})'
    entry = {
        'bands': [[round(c, 2), round(l, 2)] for c, l in rep['bands']],
        'lufs': lufs,
        'correlation': round(rep['corr_bb'], 3),
        'correlation_bands': [round(x, 3) for x in rep['corr_bands']],
        'measured_slope': round(rep['slope'], 2),
        'description': desc,
    }
    if 'render_lufs_offset' in adj:
        entry['render_lufs_offset'] = adj['render_lufs_offset']
    return pid, entry


def emit_presets(corpus_dir=None):
    """Print Python source for the NEW clusters' preset entries."""
    corpus = load_corpus(corpus_dir)
    refs = preset_source_refs(corpus)
    entries = []
    for fam in ('white', 'pink', 'brown'):
        for cl in cluster_family(corpus[fam]):
            status, _detail, _key = verdict(cl['rep'], refs)
            if status == 'NEW':
                entries.append(mined_preset_entry(cl['rep']))
    print('{')
    for pid, e in entries:
        bands = ', '.join(f'[{c}, {l}]' for c, l in e['bands'])
        print(f"    {pid!r}: {{")
        print(f"        'bands': [{bands}],")
        print(f"        'lufs': {e['lufs']},")
        print(f"        'correlation': {e['correlation']},")
        print(f"        'correlation_bands': {e['correlation_bands']},")
        print(f"        'measured_slope': {e['measured_slope']},")
        if 'render_lufs_offset' in e:
            print(f"        'render_lufs_offset': {e['render_lufs_offset']},")
        print(f"        'description': {e['description']!r},")
        print('    },')
    print('}')


def family_envelopes(corpus_dir=None):
    """Per-family variation envelopes from the corpus clusters.

    For each family: min/max fitted slope, LUFS, and broadband rho across
    the cluster representatives (distinct masters; SKIP files excluded).
    LUFS bounds are clamped to the catalog policy [-21, -12.5].
    Returns {family: {'slope': (lo, hi), 'lufs': (lo, hi), 'corr': (lo, hi)}}.
    """
    from presets import LUFS_MAX
    corpus = load_corpus(corpus_dir)
    env = {}
    for fam in ('white', 'pink', 'brown'):
        reps = []
        for cl in cluster_family(corpus[fam]):
            rep = cl['rep']
            if any(sub.lower() in rep['file'].lower() for sub in SKIP):
                continue
            reps.append(rep)
        env[fam] = {
            'slope': (round(min(r['slope'] for r in reps), 2),
                      round(max(r['slope'] for r in reps), 2)),
            'lufs': (round(max(min(r['lufs'] for r in reps), -21.0), 2),
                     round(min(max(r['lufs'] for r in reps), LUFS_MAX), 2)),
            'corr': (round(min(r['corr_bb'] for r in reps), 2),
                     round(max(r['corr_bb'] for r in reps), 2)),
        }
    return env


def emit_envelopes(corpus_dir=None):
    """Print envelopes.py source (generated file)."""
    env = family_envelopes(corpus_dir)
    print('# Generated by mine_presets.py --emit-envelopes; do not edit by hand.')
    print('# Per-family (slope dB/oct, LUFS, broadband rho) bounds across the')
    print('# corpus cluster representatives; LUFS pre-clamped to catalog policy.')
    print('FAMILY_ENVELOPES = {')
    for fam in ('white', 'pink', 'brown'):
        e = env[fam]
        print(f"    {fam!r}: {{'slope': {e['slope']}, 'lufs': {e['lufs']}, "
              f"'corr': {e['corr']}}},")
    print('}')


def main(corpus_dir=None):
    corpus = load_corpus(corpus_dir)
    refs = preset_source_refs(corpus)

    lines = []
    out = lines.append
    out('# Catalog mining report')
    out('')
    out(f'Date: {date.today().isoformat()}. Generated by `mine_presets.py` from the')
    out('three competitor analyzer JSONs (read-only).')
    out('')
    out(f'Same-master criteria: band RMS <= {BAND_RMS_TOL} dB over '
        f'{INBAND_HZ[0]:.0f} Hz-{INBAND_HZ[1] / 1000:.0f} kHz (median offset removed) '
        f'AND fitted-slope delta <= {SLOPE_TOL} dB/oct.')
    out('')
    out('Coverage: a cluster is covered when it matches the source master of a')
    out('built-in preset by the same criteria, plus broadband rho within '
        f'{CORR_TOL} of the preset\'s correlation. The built-in presets are')
    out('parametric idealizations, so coverage is judged against their measured')
    out('source files (per-band median), not their nominal spec curves.')
    out('')

    for fam in ('white', 'pink', 'brown'):
        results = corpus[fam]
        clusters = cluster_family(results)
        rows = [(verdict(cl['rep'], refs), cl) for cl in clusters]
        n_cov = sum(1 for (v, *_), _ in rows if v == 'COVERED')
        n_new = sum(1 for (v, *_), _ in rows if v == 'NEW')
        n_skip = sum(1 for (v, *_), _ in rows if v == 'SKIP')
        out(f'## {fam} - {len(results)} files -> {len(clusters)} clusters '
            f'({n_cov} covered, {n_new} new, {n_skip} skipped)')
        out('')
        for (status, detail, _key), cl in sorted(rows, key=lambda x: x[0][2]):
            rep = cl['rep']
            lo, mid, hi = rep['corr_bands']
            out(f"### {status}: {rep['file']}")
            out('')
            out(f"- members ({len(cl['members'])}):")
            for m in cl['members']:
                out(f"  - {m['file']}  (slope {m['slope']:.2f}, "
                    f"LUFS {m['lufs']:.1f}, rho {m['corr_bb']:.2f})")
            out(f"- representative: slope {rep['slope']:.2f} dB/oct, "
                f"LUFS {rep['lufs']:.1f}, rho bb {rep['corr_bb']:.2f} "
                f"(low/mid/high {lo:.2f}/{mid:.2f}/{hi:.2f})")
            out(f"- verdict: {detail}")
            out('')
        out('')

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    print(f'wrote {REPORT_PATH}', file=sys.stderr)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Mine the competitor corpus into masters / presets.')
    parser.add_argument('--emit-presets', action='store_true',
                        help='print the NEW-cluster preset entries and exit')
    parser.add_argument('--emit-envelopes', action='store_true',
                        help='print envelopes.py source and exit')
    parser.add_argument('--corpus-dir', default=None,
                        help='folder holding the three analysis JSONs '
                             '(default: $NOISE_CORPUS_DIR, else ~/Downloads)')
    cli = parser.parse_args()
    try:
        if cli.emit_presets:
            emit_presets(cli.corpus_dir)
        elif cli.emit_envelopes:
            emit_envelopes(cli.corpus_dir)
        else:
            main(cli.corpus_dir)
    except FileNotFoundError as e:
        print(f'error: {e}', file=sys.stderr)
        raise SystemExit(2)
