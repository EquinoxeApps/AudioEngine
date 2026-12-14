#!/usr/bin/env python3
"""Unit tests for the parametric noise engine core.

Run: .venv/Scripts/python -m unittest test_engine -v
"""

import json
import os
import tempfile
import unittest

import numpy as np
import scipy.signal as signal

from spectrum import (SpectrumSpec, SpectralProcessor, curve_from_bands,
                      correction_curve, combine_curves, THIRD_OCTAVE_CENTERS)
from match import load_match_target

FS = 48000


class TestSpectrumSpec(unittest.TestCase):
    def test_slope(self):
        spec = SpectrumSpec(slope_db_per_octave=-6.0, hp_hz=0.0)
        f = np.array([250.0, 500.0, 1000.0, 2000.0, 4000.0])
        g = spec.gain_db(f)
        # 0 dB anchor at 1 kHz, -6 dB per octave away from it
        self.assertAlmostEqual(g[2], 0.0, places=6)
        self.assertAlmostEqual(g[3] - g[2], -6.0, places=3)
        self.assertAlmostEqual(g[1] - g[2], 6.0, places=3)
        self.assertAlmostEqual(g[0] - g[1], 6.0, places=3)

    def test_plateau_flattens_low_end(self):
        spec = SpectrumSpec(slope_db_per_octave=-12.0, plateau_hz=100.0, hp_hz=0.0)
        f = np.array([12.5, 25.0, 50.0, 100.0])
        g = spec.gain_db(f)
        np.testing.assert_allclose(g, g[0], atol=1e-9)
        # plateau level equals the slope's level at the corner
        expected = -12.0 * np.log2(100.0 / 1000.0)
        self.assertAlmostEqual(g[0], expected, places=6)

    def test_lowpass_knee(self):
        spec = SpectrumSpec(slope_db_per_octave=0.0, lowpass_knee_hz=2000.0,
                            lowpass_order=4, hp_hz=0.0)
        g = spec.gain_db(np.array([1000.0, 2000.0, 8000.0]))
        self.assertAlmostEqual(g[0], 0.0, places=6)  # 1 kHz anchor
        self.assertAlmostEqual(g[1], -3.01, delta=0.05)  # -3 dB at the knee
        # 4th order two octaves up: -10*log10(1 + 4^8)
        self.assertAlmostEqual(g[2], -48.16, delta=0.1)

    def test_band_boost(self):
        spec = SpectrumSpec(slope_db_per_octave=0.0, hp_hz=0.0,
                            band_boosts=[(432.0, 3.0, 1.0)])
        g = spec.gain_db(np.array([432.0, 1000.0, 8000.0]))
        # +3 dB peak at 432 Hz relative to the 1 kHz anchor (the Q=1 skirt
        # lifts 1 kHz by ~0.66 dB, so the relative peak is ~+2.3 dB)
        self.assertAlmostEqual(g[0], 2.34, delta=0.35)
        self.assertAlmostEqual(g[1], 0.0, places=6)
        # far away the boost is small (RBJ skirt <-1 dB several octaves out)
        self.assertLess(abs(g[2]), 0.8)

    def test_validation(self):
        with self.assertRaises(ValueError):
            SpectrumSpec(slope_db_per_octave=-20.0)
        with self.assertRaises(ValueError):
            SpectrumSpec(slope_db_per_octave=3.0)
        with self.assertRaises(ValueError):
            SpectrumSpec(lowpass_knee_hz=2000.0, lowpass_order=12)
        with self.assertRaises(ValueError):
            SpectrumSpec(hp_hz=500.0)

    def test_values_that_give_a_non_finite_curve_are_rejected(self):
        for kw in ({'lowpass_knee_hz': 0.0}, {'lowpass_knee_hz': -2000.0},
                   {'lowpass_knee_hz': float('nan')},
                   {'band_boosts': [(432.0, 2.5, 0.0)]},
                   {'band_boosts': [(0.0, 2.5, 1.0)]},
                   {'band_boosts': [(432.0, float('inf'), 1.0)]}):
            with self.assertRaises(ValueError, msg=str(kw)):
                SpectrumSpec(slope_db_per_octave=-3.0, **kw)

    def test_positive_slope_allowed(self):
        spec = SpectrumSpec(slope_db_per_octave=1.5, hp_hz=0.0)  # competitor outlier
        g = spec.gain_db(np.array([500.0, 1000.0, 2000.0]))
        self.assertAlmostEqual(g[2] - g[1], 1.5, places=3)


class TestCurveFromBands(unittest.TestCase):
    def _bands(self, levels):
        return [(c, l) for c, l in zip(THIRD_OCTAVE_CENTERS, levels)]

    def test_roundtrip_band_levels(self):
        # A pink-ish band profile: flat in band-power terms
        levels = [-30.0] * len(THIRD_OCTAVE_CENTERS)
        fn = curve_from_bands(self._bands(levels))
        # After PSD conversion, the response must fall 3 dB/oct (bandwidth tilt)
        g = fn(np.array([250.0, 500.0, 1000.0, 2000.0]))
        self.assertAlmostEqual(g[3] - g[2], -3.0103, places=1)
        self.assertAlmostEqual(g[2], 0.0, places=6)  # anchored at 1 kHz

    def test_floor_bands_cap_not_chase(self):
        levels = [-30.0] * 26 + [-95.0, -100.0, -110.0, -115.0, -120.0]
        fn = curve_from_bands(self._bands(levels))
        # curve must not exceed the caps in the floored region; caps are
        # absolute dBFS, the curve is anchored to 0 dB at the 1 kHz level
        centers = np.array(THIRD_OCTAVE_CENTERS, float)
        f = centers[26:]
        caps = np.array([-95.0, -100.0, -110.0, -115.0, -120.0])
        anchor_level = levels[17]  # band level at 1 kHz
        g = fn(f)
        # convert caps to the anchored PSD domain (subtract anchor + tilt)
        caps_psd = caps - anchor_level - 10 * np.log10(f / 1000.0)
        np.testing.assert_array_less(g, caps_psd + 1.5)

    def test_too_few_anchors_raises(self):
        levels = [-100.0] * len(THIRD_OCTAVE_CENTERS)
        with self.assertRaises(ValueError):
            curve_from_bands(self._bands(levels))

    def test_silent_band_is_a_floor_band_and_bad_levels_are_rejected(self):
        """A band reported as -inf dBFS is a ceiling like any floored band; it
        must not turn its neighbours into NaN. NaN / +inf levels are errors."""
        levels = [-40.0] * len(THIRD_OCTAVE_CENTERS)
        silent = list(levels)
        silent[-5] = float('-inf')            # 8 kHz
        floored = list(levels)
        floored[-5] = -120.0
        f = np.array(THIRD_OCTAVE_CENTERS)
        g = curve_from_bands(self._bands(silent))(f)
        self.assertTrue(np.all(np.isfinite(g)))
        ref = curve_from_bands(self._bands(floored))(f)
        keep = (f < 5000.0) | (f > 12500.0)   # away from the silent band
        np.testing.assert_allclose(g[keep], ref[keep], atol=0.5)
        for bad in (float('nan'), float('inf')):
            broken = list(levels)
            broken[10] = bad
            with self.assertRaises(ValueError):
                curve_from_bands(self._bands(broken))

    def test_correction_curve_composes(self):
        base = SpectrumSpec(slope_db_per_octave=-3.0, hp_hz=0.0).gain_db
        corr = correction_curve([1000.0], [2.0])  # measured 2 dB hot at 1k
        combined = combine_curves(base, corr)
        f = np.array([1000.0])
        self.assertAlmostEqual(combined(f)[0], base(f)[0] - 2.0, places=1)


class TestInfrasonicHighPass(unittest.TestCase):
    """F1: band-derived curves must not pile energy below 20 Hz."""

    def _sub20_fraction(self, fn):
        # Curve-level integration at ~the shaper's FIR resolution (fs/32768)
        f = np.arange(1.46, 24000.0, 1.46)
        psd = 10.0 ** (fn(f) / 10.0)
        return psd[f < 20.0].sum() / psd.sum()

    def test_band_curves_highpass_infrasound(self):
        from presets import PRESETS, preset_gain_fn
        for pid in ('brown_depths', 'pink_classic_deep', 'brown_healing'):
            fn = preset_gain_fn(PRESETS[pid])
            self.assertLess(self._sub20_fraction(fn), 0.04, pid)

    def test_20hz_band_preserved(self):
        # The 20 Hz third-octave band spans down to ~17.8 Hz; the HP must not
        # eat it (band-integrated loss well inside the +-3 dB edge tolerance).
        from presets import PRESETS
        fn = curve_from_bands(PRESETS['brown_depths']['bands'])
        fn_no_hp = curve_from_bands(PRESETS['brown_depths']['bands'], hp_hz=0)
        f0 = np.linspace(17.8, 22.4, 50)
        self.assertLess(float(np.mean(fn_no_hp(f0) - fn(f0))), 2.0)

    def test_rendered_sub20_power(self):
        """Welch on a rendered brown_depths file: <5% of total power < 20 Hz
        (the analyzer starts at 20 Hz and cannot see this)."""
        import soundfile as sf
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'sub20.flac')
            BabyNoiseEngineOptimized(preset='brown_depths', duration_str='30 sec',
                                     seed=99).generate_and_save_optimized(p)
            x, fs = sf.read(p)
        f, psd = signal.welch(x.mean(axis=1), fs=fs, nperseg=1 << 17)
        frac = psd[f < 20.0].sum() / psd.sum()
        self.assertLess(frac, 0.05)


class TestCapCeiling(unittest.TestCase):
    """F2: codec-floor caps constrain only where the source is floored."""

    def test_cap_does_not_extrapolate_past_run(self):
        from spectrum import cap_ceiling_fn
        knots = [6300.0, 8000.0, 10000.0, 12500.0]
        levels = [-70.0, -91.0, -75.0, -72.0]
        ceil = cap_ceiling_fn(knots, levels, [False, True, False, False])
        # no constraint beyond the capped run (HF recovers above the floor)
        self.assertTrue(np.isinf(ceil(np.array([12500.0, 20000.0]))).all())
        # the lead-out anchor is not clamped below its own level
        self.assertAlmostEqual(ceil(np.array([10000.0]))[0], -75.0)
        # the cap itself is enforced at its own frequency
        self.assertAlmostEqual(ceil(np.array([8000.0]))[0], -91.0)
        # lead-in between the previous knot and the cap interpolates
        v = ceil(np.array([7000.0]))[0]
        self.assertTrue(-91.0 < v < -70.0)

    def test_non_contiguous_caps_dont_clamp_between(self):
        from spectrum import cap_ceiling_fn
        knots = [100.0, 8000.0, 10000.0, 16000.0, 20000.0]
        levels = [-40.0, -91.0, -75.0, -72.0, -95.0]
        ceil = cap_ceiling_fn(knots, levels, [False, True, False, False, True])
        # between the two cap runs the above-floor region is unconstrained
        self.assertTrue(np.isinf(ceil(np.array([12000.0]))[0]))
        # the anchor between the runs is not clamped below its own level
        self.assertAlmostEqual(ceil(np.array([10000.0]))[0], -75.0)

    def test_white_airy_hf_recovery(self):
        """white_airy's HF rise above 10 kHz survives the 8 kHz floor cap."""
        from presets import PRESETS, preset_gain_fn
        p = PRESETS['white_airy']
        src = {float(c): l for c, l in p['bands']}
        fn = preset_gain_fn(p)
        centers = np.array([10000.0, 12500.0, 16000.0, 20000.0])
        # curve-implied band level relative to the 1 kHz band, vs source
        got = (fn(centers) - fn(np.array([1000.0]))[0]
               + 10.0 * np.log10(centers / 1000.0))
        want = np.array([src[c] - src[1000.0] for c in centers])
        np.testing.assert_allclose(got, want, atol=1.0)

    def test_monotone_floored_tail_still_capped(self):
        """Presets with genuinely floored tails keep honoring the caps."""
        from presets import PRESETS, preset_gain_fn
        for pid in ('brown_lounge', 'pink_mono'):
            p = PRESETS[pid]
            src = {float(c): l for c, l in p['bands']}
            caps = [(c, l) for c, l in src.items() if l <= -90.0]
            self.assertTrue(caps, pid)
            fn = preset_gain_fn(p)
            g1k = fn(np.array([1000.0]))[0]
            for c, l in caps:
                band = fn(np.array([c]))[0] - g1k + 10.0 * np.log10(c / 1000.0)
                self.assertLessEqual(band, l - src[1000.0] + 1.6, f'{pid} {c} Hz')


class TestAnalyzerCorrBandWeights(unittest.TestCase):
    """F9: the analyzer mirror uses |H|^4 (sosfiltfilt) and is defined once."""

    def test_fourth_power_weighting(self):
        from spectrum import analyzer_corr_band_weights
        f = np.logspace(np.log10(10.0), np.log10(24000.0), 8192)
        w = analyzer_corr_band_weights(f, 48000)
        self.assertEqual(len(w), 3)
        mid = w[1]
        # passband ~1 at 1 kHz
        self.assertAlmostEqual(mid[np.argmin(abs(f - 1000.0))], 1.0, places=2)
        # at the 250 Hz crossover |H|^2 ~ 0.5 per side, so |H|^4 ~ 0.25
        self.assertAlmostEqual(mid[np.argmin(abs(f - 250.0))], 0.25, delta=0.05)
        self.assertAlmostEqual(w[0][np.argmin(abs(f - 250.0))], 0.25, delta=0.05)


class TestSpectralProcessor(unittest.TestCase):
    def test_non_finite_curve_is_an_input_error(self):
        with self.assertRaises(ValueError):
            SpectralProcessor(48000, lambda f: np.full(np.shape(f), np.nan))

    def test_chunk_seam_continuity(self):
        """Chunked processing is sample-identical to one-shot processing."""
        spec = SpectrumSpec(slope_db_per_octave=-8.0, plateau_hz=80.0,
                            lowpass_knee_hz=3000.0, lowpass_order=4)
        rng = np.random.default_rng(7)
        n = 3 * FS + 12345
        src = rng.standard_normal((n, 3))

        p1 = SpectralProcessor(FS, spec.gain_db, correlation=0.4)
        whole = p1.process(src[:, 0], src[:, 1], src[:, 2])

        p2 = SpectralProcessor(FS, spec.gain_db, correlation=0.4)
        outs = []
        i = 0
        while i < n:
            j = min(i + FS, n)
            outs.append(p2.process(src[i:j, 0], src[i:j, 1], src[i:j, 2]))
            i = j
        chunked = np.vstack(outs)
        np.testing.assert_allclose(whole, chunked, atol=1e-9)

        # No step discontinuities at chunk seams: sample-to-sample deltas at
        # seams stay within the range of ordinary interior deltas
        d = np.abs(np.diff(whole[:, 0]))
        seam_deltas = d[FS - 1::FS]
        self.assertLess(seam_deltas.max(), d.max() + 1e-9)

    def test_frequency_response(self):
        """The processor actually applies the designed curve to noise."""
        spec = SpectrumSpec(slope_db_per_octave=-6.0, plateau_hz=100.0, hp_hz=8.0)
        p = SpectralProcessor(FS, spec.gain_db, correlation=1.0)
        rng = np.random.default_rng(3)
        src = rng.standard_normal((10 * FS, 3))
        out = p.process(src[:, 0], src[:, 1], src[:, 2])
        f, psd = signal.welch(out[:, 0], fs=FS, nperseg=1 << 16)
        for fq, tol in ((500.0, 1.0), (2000.0, 1.0), (8000.0, 3.0)):
            i = np.argmin(np.abs(f - fq))
            expected = spec.gain_db(np.array([fq]))[0]
            # single-bin welch estimates suffer Hann-mainlobe leakage where the
            # response is steep, hence the looser tolerance at 8 kHz
            measured = 10 * np.log10(psd[i] / psd[np.argmin(np.abs(f - 1000.0))])
            self.assertAlmostEqual(measured, expected, delta=tol)


class TestDeterminism(unittest.TestCase):
    def test_same_seed_identical_bytes(self):
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i in range(2):
                e = BabyNoiseEngineOptimized(noise_type='pink', duration_str='15 sec',
                                             seed=555)
                p = os.path.join(td, f'det{i}.flac')
                e.generate_and_save_optimized(p)
                paths.append(p)
            b0 = open(paths[0], 'rb').read()
            b1 = open(paths[1], 'rb').read()
        self.assertEqual(b0, b1)

    def test_different_seed_differs(self):
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for s in (1, 2):
                e = BabyNoiseEngineOptimized(noise_type='white', duration_str='15 sec',
                                             seed=s)
                p = os.path.join(td, f'det{s}.flac')
                e.generate_and_save_optimized(p)
                paths.append(p)
            b0 = open(paths[0], 'rb').read()
            b1 = open(paths[1], 'rb').read()
        self.assertNotEqual(b0, b1)


class TestCorrelationTargeting(unittest.TestCase):
    def _render(self, **kw):
        import soundfile as sf
        from app import BabyNoiseEngineOptimized
        spec = SpectrumSpec(slope_db_per_octave=0.0)
        with tempfile.TemporaryDirectory() as td:
            e = BabyNoiseEngineOptimized(spec=spec, duration_str='20 sec',
                                         target_lufs=-20.0, seed=11, **kw)
            p = os.path.join(td, 'c.flac')
            e.generate_and_save_optimized(p)
            x, _ = sf.read(p)
        return x

    def test_broadband_correlation(self):
        x = self._render(correlation=0.5)
        rho = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        self.assertAlmostEqual(rho, 0.5, delta=0.1)

    def test_mono_and_wide(self):
        x = self._render(correlation=1.0)
        np.testing.assert_allclose(x[:, 0], x[:, 1], atol=1e-4)
        x = self._render(correlation=0.0)
        rho = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
        self.assertAlmostEqual(rho, 0.0, delta=0.1)

    def test_per_band_correlation(self):
        x = self._render(correlation_bands=(0.0, 0.5, -0.8))
        for (lo, hi), target in zip([(20.0, 250.0), (250.0, 4000.0), (4000.0, 22800.0)],
                                    (0.0, 0.5, -0.8)):
            sos = signal.butter(4, [lo, min(hi, 24000 * 0.99)], btype='band',
                                output='sos', fs=FS)
            fl = signal.sosfilt(sos, x[:, 0])
            fr = signal.sosfilt(sos, x[:, 1])
            rho = np.corrcoef(fl, fr)[0, 1]
            self.assertAlmostEqual(rho, target, delta=0.1,
                                   msg=f"band {lo}-{hi} Hz")

    def test_legacy_stereo_width_mapping(self):
        """stereo_width 0 -> rho 1, width 1 -> rho 0 (linear)."""
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(noise_type='white', duration_str='15 sec',
                                     stereo_width=0.25)
        self.assertAlmostEqual(e.correlation, 0.75)
        e = BabyNoiseEngineOptimized(noise_type='white', duration_str='15 sec',
                                     stereo_width=0.0)
        self.assertAlmostEqual(e.correlation, 1.0)


class TestNoiseTypeAliases(unittest.TestCase):
    def test_noise_type_resolves_to_preset(self):
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(noise_type='pink', duration_str='15 sec')
        self.assertEqual(e.mode, 'preset')
        self.assertEqual(e.preset_id, 'pink_textbook')
        e = BabyNoiseEngineOptimized(noise_type='white', duration_str='15 sec')
        self.assertEqual(e.mode, 'preset')
        self.assertEqual(e.preset_id, 'white_dark')
        e = BabyNoiseEngineOptimized(noise_type='brown', duration_str='15 sec')
        self.assertEqual(e.mode, 'preset')
        self.assertEqual(e.preset_id, 'brown_standard')

    def test_removed_kwargs_raise_typeerror(self):
        from app import BabyNoiseEngineOptimized
        for kw in ({'audience': 'baby'}, {'texture': 'raw'},
                   {'profile': 'standard'}, {'brown_variant': 'deep'}):
            with self.assertRaises(TypeError, msg=f"kwarg {kw} should be rejected"):
                BabyNoiseEngineOptimized(noise_type='pink', duration_str='15 sec', **kw)


class TestBandCurvePresets(unittest.TestCase):
    """Presets may carry measured 'bands' instead of a parametric 'spec'."""

    def _bands_entry(self, level=-40.0):
        return {'bands': [[c, level] for c in THIRD_OCTAVE_CENTERS],
                'lufs': -16.0, 'correlation': 0.3, 'measured_slope': -3.0,
                'description': 'unit test'}

    def test_preset_gain_fn_from_bands(self):
        from presets import preset_gain_fn
        fn = preset_gain_fn(self._bands_entry())
        g = fn(np.array([500.0, 1000.0, 2000.0]))
        # Flat band levels -> -3 dB/oct PSD tilt, anchored 0 dB at 1 kHz
        self.assertAlmostEqual(g[1], 0.0, places=6)
        self.assertAlmostEqual(g[2] - g[1], -3.0103, places=1)
        self.assertAlmostEqual(g[1] - g[0], -3.0103, places=1)

    def test_preset_gain_fn_from_spec(self):
        from presets import preset_gain_fn
        spec = SpectrumSpec(slope_db_per_octave=-6.0, hp_hz=0.0)
        fn = preset_gain_fn({'spec': spec})
        g = fn(np.array([1000.0, 2000.0]))
        self.assertAlmostEqual(g[0], 0.0, places=6)
        self.assertAlmostEqual(g[1] - g[0], -6.0, places=3)

    def test_bands_preset_renders(self):
        from unittest import mock
        from app import BabyNoiseEngineOptimized
        entry = self._bands_entry()
        with mock.patch.dict('presets.PRESETS', {'unit_test_bands': entry}):
            e = BabyNoiseEngineOptimized(preset='unit_test_bands',
                                         duration_str='15 sec', seed=3)
            self.assertEqual(e.mode, 'preset')
            self.assertEqual(e.preset_id, 'unit_test_bands')
            self.assertEqual(e.target_lufs, -16.0)
            self.assertEqual(e.correlation, 0.3)
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, 'b.flac')
                e.generate_and_save_optimized(p)
                self.assertTrue(os.path.exists(p))


class TestDedupeCriteria(unittest.TestCase):
    """mine_presets same-master / coverage criteria (pure functions)."""

    def _bands(self, levels):
        return [(c, l) for c, l in zip(THIRD_OCTAVE_CENTERS, levels)]

    def test_band_rms_ignores_broadband_offset(self):
        from mine_presets import band_rms_db
        a = self._bands([-30.0] * 31)
        b = self._bands([-25.0] * 31)  # same shape, +5 dB
        self.assertAlmostEqual(band_rms_db(a, b), 0.0, places=6)

    def test_same_master(self):
        from mine_presets import same_master
        a = self._bands([-30.0 - 0.5 * i for i in range(31)])
        shifted = self._bands([-25.0 - 0.5 * i for i in range(31)])
        self.assertTrue(same_master(a, -6.0, shifted, -6.2))     # offset only
        self.assertFalse(same_master(a, -6.0, shifted, -7.0))    # slope differs
        tilted = self._bands([-30.0 - 0.5 * i - 0.4 * i for i in range(31)])
        self.assertFalse(same_master(a, -6.0, tilted, -6.0))     # shape differs

    def test_covered_by_preset_rho_gate(self):
        from mine_presets import covered_by_preset
        a = self._bands([-30.0] * 31)
        ref = {'bands': self._bands([-35.0] * 31), 'slope': -6.0, 'corr': 0.5}
        cov, det = covered_by_preset(a, -6.1, 0.55, ref)
        self.assertTrue(cov)
        cov, det = covered_by_preset(a, -6.1, 0.8, ref)  # rho 0.3 off -> not covered
        self.assertFalse(cov)
        self.assertAlmostEqual(det['corr_delta'], 0.3, places=6)


class TestCustomPresets(unittest.TestCase):
    def _entry(self, lufs=-16.0):
        return {'bands': [[c, -40.0] for c in THIRD_OCTAVE_CENTERS],
                'lufs': lufs, 'correlation': 0.2,
                'correlation_bands': [0.2, 0.2, 0.2],
                'measured_slope': -3.0, 'description': 'unit test custom'}

    def test_lufs_clamp_policy(self):
        from presets import clamp_preset_lufs
        self.assertEqual(clamp_preset_lufs(-16.0), (-16.0, None))
        self.assertEqual(clamp_preset_lufs(-22.0), (-22.0, None))
        v, note = clamp_preset_lufs(-27.0)
        self.assertEqual(v, -18.0)
        self.assertIn('clamped', note)
        v, note = clamp_preset_lufs(-10.0)
        self.assertEqual(v, -12.5)
        self.assertIn('clamped', note)

    def test_save_load_render_roundtrip(self):
        from unittest import mock
        from presets import save_custom_preset, load_custom_presets
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'presets_custom.json')
            save_custom_preset('unit_custom', self._entry(), path=path)
            loaded = load_custom_presets(path)
            self.assertIn('unit_custom', loaded)
            self.assertEqual(loaded['unit_custom']['lufs'], -16.0)
            # renders through the normal preset path
            with mock.patch.dict('presets.PRESETS', loaded):
                e = BabyNoiseEngineOptimized(preset='unit_custom',
                                             duration_str='15 sec', seed=1)
                self.assertEqual(e.mode, 'preset')
                e.generate_and_save_optimized(os.path.join(td, 'c.flac'))

    def test_save_rejects_builtin_and_bad_ids(self):
        from presets import save_custom_preset
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'presets_custom.json')
            with self.assertRaises(ValueError):
                save_custom_preset('white_dark', self._entry(), path=path)
            with self.assertRaises(ValueError):
                save_custom_preset('Bad ID!', self._entry(), path=path)

    def test_preset_entry_from_match_clamps_quiet_sources(self):
        from presets import preset_entry_from_match
        from match import target_from_result
        result = {
            'file': 'quiet.mp3',
            'loudness': {'lufs_integrated': -27.0},
            'stereo_correlation': {'broadband': 0.9, 'low': 1.0, 'mid': 0.9, 'high': 0.8},
            'spectral': {'slope_db_per_octave': -11.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -60.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }
        entry = preset_entry_from_match(target_from_result(result))
        self.assertEqual(entry['lufs'], -18.0)
        self.assertIn('clamped', entry['description'])
        self.assertEqual(entry['correlation_bands'], [1.0, 0.9, 0.8])
        self.assertEqual(len(entry['bands']), 31)


class TestVariation(unittest.TestCase):
    """--vary: seeded spectral variation within family envelopes."""

    def _render_bytes(self, tmp, name, **kw):
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(duration_str='15 sec', **kw)
        p = os.path.join(tmp, name)
        e.generate_and_save_optimized(p)
        with open(p, 'rb') as fh:
            return fh.read()

    def test_same_seed_same_vary_identical_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            b0 = self._render_bytes(td, 'a.flac', preset='white_dark', seed=7, vary=0.5)
            b1 = self._render_bytes(td, 'b.flac', preset='white_dark', seed=7, vary=0.5)
        self.assertEqual(b0, b1)

    def test_vary_zero_is_identical_to_no_flag(self):
        with tempfile.TemporaryDirectory() as td:
            b0 = self._render_bytes(td, 'a.flac', preset='white_dark', seed=7)
            b1 = self._render_bytes(td, 'b.flac', preset='white_dark', seed=7, vary=0.0)
        self.assertEqual(b0, b1)

    def test_different_vary_differs(self):
        with tempfile.TemporaryDirectory() as td:
            b0 = self._render_bytes(td, 'a.flac', preset='white_dark', seed=7, vary=0.2)
            b1 = self._render_bytes(td, 'b.flac', preset='white_dark', seed=7, vary=0.6)
        self.assertNotEqual(b0, b1)

    def test_sample_variation_pure(self):
        from variation import sample_variation
        c = np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64)
        fn1, lufs1, corr1, cb1 = sample_variation('pink_classic_deep', 42, 0.5)
        fn2, lufs2, corr2, cb2 = sample_variation('pink_classic_deep', 42, 0.5)
        np.testing.assert_allclose(fn1(c), fn2(c), atol=1e-12)
        self.assertEqual((lufs1, corr1, cb1), (lufs2, corr2, cb2))
        fn3, *_ = sample_variation('pink_classic_deep', 43, 0.5)
        self.assertGreater(np.max(np.abs(fn1(c) - fn3(c))), 0.01)

    def test_vary_zero_returns_base_target(self):
        from presets import PRESETS, preset_gain_fn
        from spectrum import load_corrections, apply_stored_correction
        from variation import sample_variation, CORRECTIONS_PATH
        c = np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64)
        p = PRESETS['white_dark']
        base_fn, _, _ = apply_stored_correction(
            preset_gain_fn(p), load_corrections(CORRECTIONS_PATH))
        fn, lufs, corr, cb = sample_variation('white_dark', 42, 0.0)
        np.testing.assert_allclose(fn(c), base_fn(c), atol=1e-9)
        self.assertEqual(lufs, p['lufs'])
        self.assertEqual(corr, p['correlation'])
        self.assertEqual(cb, p.get('correlation_bands'))

    def test_envelope_clamp_edge_presets(self):
        from envelopes import FAMILY_ENVELOPES
        from variation import sample_variation, predict_fitted_slope
        for pid in ('brown_abyss', 'white_velvet', 'pink_thick'):
            lo, hi = FAMILY_ENVELOPES[pid.split('_')[0]]['slope']
            for seed in range(20):
                fn, *_ = sample_variation(pid, seed, 1.0)
                slope = predict_fitted_slope(fn)
                self.assertGreaterEqual(slope, lo - 1e-9, msg=f'{pid} seed {seed}')
                self.assertLessEqual(slope, hi + 1e-9, msg=f'{pid} seed {seed}')

    def test_lufs_and_corr_clamps(self):
        from envelopes import FAMILY_ENVELOPES
        from presets import PRESETS
        from variation import sample_variation
        for pid in ('white_dark', 'pink_classic_deep', 'brown_standard',
                    'brown_lounge', 'white_velvet'):
            env = FAMILY_ENVELOPES[pid.split('_')[0]]
            for seed in range(10):
                _, lufs, corr, cb = sample_variation(pid, seed, 1.0)
                self.assertGreaterEqual(lufs, env['lufs'][0] - 1e-9)
                self.assertLessEqual(lufs, env['lufs'][1] + 1e-9)
                if PRESETS[pid].get('correlation_bands') is not None:
                    # Broadband is derived (energy-weighted mean of the bands)
                    self.assertGreaterEqual(corr, min(cb) - 1e-9)
                    self.assertLessEqual(corr, max(cb) + 1e-9)
                else:
                    self.assertGreaterEqual(corr, max(env['corr'][0], -1.0) - 1e-9)
                    self.assertLessEqual(corr, min(env['corr'][1], 1.0) + 1e-9)
                if cb is not None:
                    for r in cb:
                        self.assertTrue(-1.0 <= r <= 1.0)

    def test_derived_broadband_corr(self):
        """Derived broadband rho is an energy-weighted mean of the per-band
        targets: within [min, max] of the bands, and near rho_low for steep
        spectra (the low band dominates the energy)."""
        from presets import PRESETS
        from variation import sample_variation
        banded = [pid for pid in ('pink_classic_deep', 'pink_cradle', 'pink_deep',
                                  'brown_healing', 'brown_depths', 'white_velvet',
                                  'white_airy', 'white_drift')]
        for pid in banded:
            for seed in range(20):
                _, _, corr, cb = sample_variation(pid, seed, 0.5)
                self.assertIsNotNone(cb, pid)
                self.assertGreaterEqual(corr, min(cb) - 1e-9, f'{pid} seed {seed}')
                self.assertLessEqual(corr, max(cb) + 1e-9, f'{pid} seed {seed}')
                # steep spectra (slope < -8): low band dominates the energy
                if PRESETS[pid]['measured_slope'] < -8.0:
                    self.assertLessEqual(abs(corr - cb[0]), abs(corr - cb[2]),
                                         f'{pid} seed {seed}')

    def test_vary_rejected_with_spec_and_match(self):
        from app import BabyNoiseEngineOptimized
        with self.assertRaises(ValueError):
            BabyNoiseEngineOptimized(spec=SpectrumSpec(slope_db_per_octave=-6.0),
                                     duration_str='15 sec', vary=0.5)
        from match import target_from_result
        result = {
            'file': 'x.mp3',
            'loudness': {'lufs_integrated': -14.0},
            'stereo_correlation': {'broadband': 0.5, 'low': 0.5, 'mid': 0.5, 'high': 0.5},
            'spectral': {'slope_db_per_octave': -6.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -40.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }
        with self.assertRaises(ValueError):
            BabyNoiseEngineOptimized(match_target=target_from_result(result),
                                     duration_str='15 sec', vary=0.5)


class TestCorrelationOverrideSemantics(unittest.TestCase):
    """F3: an explicit correlation override clears per-band structure."""

    def test_explicit_correlation_clears_bands(self):
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(preset='pink_classic_deep', duration_str='15 sec',
                                     correlation=1.0, seed=5)
        self.assertIsNone(e.correlation_bands)
        self.assertEqual(e.correlation, 1.0)
        # SpectralProcessor receives broadband 1.0, no bands
        self.assertFalse(e.spectral_processor._per_band)
        self.assertEqual(e.spectral_processor.rhos, [1.0, 1.0, 1.0])

    def test_explicit_bands_beat_broadband(self):
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(preset='pink_classic_deep', duration_str='15 sec',
                                     correlation=0.5,
                                     correlation_bands=(0.1, 0.2, 0.3), seed=5)
        self.assertEqual(tuple(e.correlation_bands), (0.1, 0.2, 0.3))

    def test_rendered_mono_and_wide_override(self):
        import soundfile as sf
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            e = BabyNoiseEngineOptimized(preset='pink_classic_deep',
                                         duration_str='15 sec',
                                         correlation=1.0, seed=5)
            p = os.path.join(td, 'm.flac')
            e.generate_and_save_optimized(p)
            x, _ = sf.read(p)
            np.testing.assert_allclose(x[:, 0], x[:, 1], atol=1e-4)
            e = BabyNoiseEngineOptimized(preset='pink_classic_deep',
                                         duration_str='15 sec',
                                         correlation=0.0, seed=5)
            p = os.path.join(td, 'w.flac')
            e.generate_and_save_optimized(p)
            x, _ = sf.read(p)
            rho = np.corrcoef(x[:, 0], x[:, 1])[0, 1]
            self.assertAlmostEqual(rho, 0.0, delta=0.1)

    def test_override_applies_in_match_mode(self):
        from app import BabyNoiseEngineOptimized
        from match import target_from_result
        result = {
            'file': 'm.mp3',
            'loudness': {'lufs_integrated': -14.0},
            'stereo_correlation': {'broadband': 0.5, 'low': 0.6, 'mid': 0.5, 'high': 0.4},
            'spectral': {'slope_db_per_octave': -6.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -40.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }
        e = BabyNoiseEngineOptimized(match_target=target_from_result(result),
                                     duration_str='15 sec', seed=1)
        self.assertEqual(tuple(e.correlation_bands), (0.6, 0.5, 0.4))
        e = BabyNoiseEngineOptimized(match_target=target_from_result(result),
                                     duration_str='15 sec', correlation=0.9, seed=1)
        self.assertEqual(e.correlation, 0.9)
        self.assertIsNone(e.correlation_bands)
        self.assertEqual(e.spectral_processor.target_rhos, [0.9, 0.9, 0.9])


class TestLufsOffsetComposition(unittest.TestCase):
    """A requested LUFS is what the file should measure (target_lufs_analyzer);
    render_lufs_offset composes into the render target only."""

    def _with_offset_preset(self):
        """A preset carrying an offset (no built-in has one since v6)."""
        from unittest import mock
        from presets import PRESETS
        entry = dict(PRESETS['brown_analog'], render_lufs_offset=0.7)
        return mock.patch.dict('presets.PRESETS', {'brown_offset_test': entry})

    def test_lufs_override_is_what_the_file_measures(self):
        from app import BabyNoiseEngineOptimized
        with self._with_offset_preset():
            e = BabyNoiseEngineOptimized(preset='brown_offset_test', duration_str='15 sec',
                                         target_lufs=-18.0, seed=5)
        self.assertEqual(e.target_lufs_analyzer, -18.0)      # file measures
        self.assertAlmostEqual(e.target_lufs, -18.0 + 0.7)   # render value

    def test_default_lufs_carries_offset(self):
        from app import BabyNoiseEngineOptimized
        with self._with_offset_preset():
            e = BabyNoiseEngineOptimized(preset='brown_offset_test', duration_str='15 sec',
                                         seed=5)
        self.assertEqual(e.target_lufs_analyzer, -21.7)
        self.assertAlmostEqual(e.target_lufs, -21.0)

    def test_no_builtin_preset_carries_an_offset(self):
        """v6: with the standard K-weighting the files measure their target
        (brown_analog's +0.7 was mostly the engine's own meter error)."""
        from presets import PRESETS, load_custom_presets
        custom = load_custom_presets()
        self.assertEqual([p for p in PRESETS if p not in custom
                          and PRESETS[p].get('render_lufs_offset')], [])

    def test_offset_free_presets_unchanged(self):
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(preset='white_dark', duration_str='15 sec',
                                     target_lufs=-19.0, seed=5)
        self.assertEqual(e.target_lufs, -19.0)
        self.assertEqual(e.target_lufs_analyzer, -19.0)


class TestVariationCustomPresets(unittest.TestCase):
    """F4/F5: --vary on custom presets; LUFS clamp never moves the base."""

    def _entry(self, bands=None, **kw):
        bands = bands if bands is not None else [[c, -40.0] for c in THIRD_OCTAVE_CENTERS]
        e = {'bands': bands, 'lufs': -16.0, 'correlation': 0.2,
             'correlation_bands': [0.2, 0.2, 0.2], 'measured_slope': -6.0,
             'description': 'unit test'}
        e.update(kw)
        return e

    def test_missing_family_clean_error(self):
        from unittest import mock
        from variation import sample_variation
        with mock.patch.dict('presets.PRESETS', {'ocean': self._entry()}):
            with self.assertRaises(ValueError) as ctx:
                sample_variation('ocean', 1, 0.5)
        self.assertIn("no family", str(ctx.exception))
        self.assertIn("--family", str(ctx.exception))

    def test_stored_family_used(self):
        from unittest import mock
        from variation import sample_variation
        with mock.patch.dict('presets.PRESETS', {'ocean': self._entry(family='brown')}):
            _, lufs, _, cb = sample_variation('ocean', 1, 0.5)
            self.assertTrue(-21.0 <= lufs <= -12.5)
            self.assertEqual(len(cb), 3)

    def test_family_inference_and_override(self):
        from presets import preset_entry_from_match
        from match import target_from_result
        result = {
            'file': 'x.mp3',
            'loudness': {'lufs_integrated': -14.0},
            'stereo_correlation': {'broadband': 0.5, 'low': 0.5, 'mid': 0.5, 'high': 0.5},
            'spectral': {'slope_db_per_octave': -6.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -40.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }
        target = target_from_result(result)
        entry = preset_entry_from_match(target)
        self.assertIn(entry['family'], ('white', 'pink', 'brown'))
        entry = preset_entry_from_match(target, family='brown')
        self.assertEqual(entry['family'], 'brown')
        with self.assertRaises(ValueError):
            preset_entry_from_match(target, family='dubstep')

    def test_partial_band_list_renders_and_varies(self):
        from unittest import mock
        from variation import sample_variation
        from app import BabyNoiseEngineOptimized
        bands = [[c, -40.0] for c in THIRD_OCTAVE_CENTERS[:29]]  # 29 of 31
        entry = self._entry(bands=bands, family='pink')
        with mock.patch.dict('presets.PRESETS', {'partial_test': entry}):
            fn, *_ = sample_variation('partial_test', 3, 0.5)
            # the two missing band centers are still covered by the curve
            self.assertTrue(np.isfinite(
                fn(np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64))).all())
            with tempfile.TemporaryDirectory() as td:
                e = BabyNoiseEngineOptimized(preset='partial_test',
                                             duration_str='15 sec', seed=3)
                e.generate_and_save_optimized(os.path.join(td, 'p.flac'))
                e = BabyNoiseEngineOptimized(preset='partial_test',
                                             duration_str='15 sec', seed=3, vary=0.5)
                e.generate_and_save_optimized(os.path.join(td, 'pv.flac'))

    def test_slope_clamp_never_moves_base(self):
        """A preset filed under a family whose slope envelope it sits outside
        is perturbed around its own slope, not dragged to the envelope."""
        from unittest import mock
        from presets import PRESETS, preset_gain_fn
        from variation import sample_variation, predict_fitted_slope
        from envelopes import FAMILY_ENVELOPES
        entry = self._entry(bands=PRESETS['brown_depths']['bands'], family='white')
        base = preset_gain_fn(entry)
        base_slope = predict_fitted_slope(base)
        self.assertLess(base_slope, FAMILY_ENVELOPES['white']['slope'][0])  # outside
        f = np.array([50.0, 100.0, 1000.0, 4000.0])
        with mock.patch.dict('presets.PRESETS', {'white_myfind': entry}):
            for seed in (1, 2, 3):
                fn, _, _, _ = sample_variation('white_myfind', seed, 0.01, corrections={})
                np.testing.assert_allclose(fn(f), base(f), atol=0.5)
                self.assertAlmostEqual(predict_fitted_slope(fn), base_slope, delta=0.1)

    def test_lufs_clamp_never_moves_base(self):
        """F5: below-floor presets keep their base LUFS at any vary > 0."""
        from variation import sample_variation
        for pid, base in (('brown_analog', -21.7), ('pink_cradle', -21.09)):
            for seed in range(10):
                _, lufs, *_ = sample_variation(pid, seed, 0.01)
                self.assertAlmostEqual(lufs, base, delta=0.1, msg=f'{pid} seed {seed}')

    def test_vary_to_zero_continuity(self):
        """F5: lufs/corr at vary=epsilon approach vary=0 for every preset."""
        from presets import PRESETS
        from variation import sample_variation
        for pid in PRESETS:
            _, l0, c0, _ = sample_variation(pid, 7, 0.0)
            _, le, ce, _ = sample_variation(pid, 7, 1e-4)
            self.assertAlmostEqual(le, l0, delta=0.02, msg=pid)
            self.assertAlmostEqual(ce, c0, delta=0.02, msg=pid)


class TestLookaheadLimiter(unittest.TestCase):
    """F10d: limiter behavior with the float32 / cached-kernel oversampling path."""

    def _run(self, x, threshold_db=-1.0):
        from app import LookaheadLimiter, LimiterConfig
        cfg = LimiterConfig(threshold_db=threshold_db)
        lim = LookaheadLimiter(cfg)
        out = lim.process(x)
        tail = lim.process(np.zeros((cfg.lookahead_samples, cfg.channels),
                                    dtype=np.float32))
        return np.vstack([out, tail]), cfg

    def test_limits_true_peaks(self):
        rng = np.random.default_rng(0)
        x = (rng.standard_normal((48000, 2)) * 0.5).astype(np.float32)  # hot
        out, cfg = self._run(x)
        la = cfg.lookahead_samples
        self.assertLessEqual(float(np.max(np.abs(out[la:la + len(x)]))),
                             cfg.threshold_linear * 1.02)

    def test_quiet_signal_passes_unchanged(self):
        rng = np.random.default_rng(1)
        x = (rng.standard_normal((48000, 2)) * 0.01).astype(np.float32)  # below the ceiling
        out, cfg = self._run(x)
        la = cfg.lookahead_samples
        np.testing.assert_allclose(out[la:la + len(x)], x, atol=1e-4)

    def test_static_gain_never_boosts(self):
        """v5: no knee - unity gain up to the ceiling, never above unity
        (the v4 'soft knee' raised peaks just under the ceiling by 0.25 dB)."""
        from app import LookaheadLimiter, LimiterConfig
        cfg = LimiterConfig(threshold_db=-1.0)
        peaks = np.linspace(0.0, 1.5, 301)
        g = LookaheadLimiter(cfg)._calculate_gain_reduction_vectorized(peaks)
        self.assertLessEqual(float(g.max()), 1.0)
        under = peaks <= cfg.threshold_linear
        np.testing.assert_array_equal(g[under], 1.0)
        np.testing.assert_allclose((peaks * g)[~under], cfg.threshold_linear)


    def test_release_is_slow_and_attack_is_fast(self):
        """v6: after a dip the gain recovers with the 50 ms release, not the
        0.5 ms attack (v5 used the attack coefficient for both)."""
        from app import LookaheadLimiter, LimiterConfig
        cfg = LimiterConfig(threshold_db=-1.0)
        target = np.ones(12000)
        target[1000:1240] = 0.5
        env = LookaheadLimiter(cfg)._apply_envelope_vectorized(target)
        step = 1.0 - 1.0 / np.e                       # 63 % of the way
        attack = int(np.argmax(env[1000:] <= 1.0 - step * 0.5))
        low = env[1239]
        release = int(np.argmax(env[1240:] >= low + step * (1.0 - low)))
        self.assertAlmostEqual(attack, 0.5e-3 * cfg.sample_rate, delta=2)
        self.assertAlmostEqual(release, 50e-3 * cfg.sample_rate, delta=5)
        self.assertTrue(np.all(env <= 1.0))
        self.assertTrue(np.all(env[1000:1240] >= 0.5))

    def test_envelope_matches_the_per_sample_rule_for_any_block_split(self):
        from app import LookaheadLimiter, LimiterConfig
        cfg = LimiterConfig(threshold_db=-1.0)
        rng = np.random.default_rng(0)
        target = np.minimum(1.0, 0.6 + 0.5 * np.abs(rng.standard_normal(600)))
        target = np.repeat(target, 37)[:20000]
        target[:3000] = 1.0
        expected = np.empty(len(target))
        y = 1.0
        for n, x in enumerate(target):
            c = cfg.attack_coeff if x < y else cfg.release_coeff
            y = (1.0 - c) * x + c * y
            expected[n] = y
        whole = LookaheadLimiter(cfg)._apply_envelope_vectorized(target)
        np.testing.assert_allclose(whole, expected, rtol=0, atol=1e-12)
        lim = LookaheadLimiter(cfg)
        pieces = np.concatenate([lim._apply_envelope_vectorized(part)
                                 for part in np.array_split(target, 13)])
        np.testing.assert_array_equal(pieces, whole)


class TestFadesAndDuration(unittest.TestCase):
    """F7: true 5 s fades (global sample position) + minimum duration."""

    def test_fades_span_chunks(self):
        """First/last 5 s follow the squared ramp; the body is unfaded."""
        import soundfile as sf
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            # flat spectrum: short correlation time, so per-frame RMS tracks
            # the fade envelope tightly
            e = BabyNoiseEngineOptimized(spec=SpectrumSpec(slope_db_per_octave=0.0),
                                         duration_str='30 sec', target_lufs=-20.0,
                                         seed=5)
            p = os.path.join(td, 'f.flac')
            e.generate_and_save_optimized(p)
            x, fs = sf.read(p)
        frame = int(0.1 * fs)
        mono = x[:, 0]
        nfr = len(mono) // frame
        rms = np.sqrt(np.mean(mono[:nfr * frame].reshape(nfr, frame) ** 2, axis=1))
        body = np.median(rms[100:200])  # 10-20 s: unfaded body
        t = (np.arange(50) + 0.5) * 0.1
        # fade-in over the first 5 s (50 frames), spanning five 1 s chunks
        np.testing.assert_allclose(rms[:50] / body, (t / 5.0) ** 2, atol=0.08)
        # fade-out over the last 5 s
        np.testing.assert_allclose(rms[-50:] / body, ((5.0 - t) / 5.0) ** 2, atol=0.08)
        # samples between the fades are unfaded
        self.assertLess(np.abs(rms[50:250] / body - 1.0).max(), 0.10)

    def test_min_duration_enforced(self):
        from app import BabyNoiseEngineOptimized
        with self.assertRaises(ValueError) as ctx:
            BabyNoiseEngineOptimized(noise_type='pink', duration_str='10 sec')
        self.assertIn('at least', str(ctx.exception))
        with self.assertRaises(ValueError):
            BabyNoiseEngineOptimized(noise_type='pink', duration_str='0.2 min')


class TestLufsMeter(unittest.TestCase):
    """F8: every 100 ms hop is metered; non-48 kHz construction raises."""

    def test_lufs_meter_counts_every_hop(self):
        """10 windows per second of audio (after the first 400 ms window)."""
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(spec=SpectrumSpec(slope_db_per_octave=-3.0),
                                     duration_str='30 sec', seed=1)
        rng = np.random.default_rng(0)
        for _ in range(30):
            e.update_lufs_measurement(rng.standard_normal((e.chunk_samples, 2)) * 0.1)
        win = e.lufs_state['momentary_window_samples']
        hop = e.lufs_state['hop_samples']
        expected = (30 * e.chunk_samples - win) // hop + 1
        self.assertEqual(len(e.lufs_state['ungated_powers']), expected)

    def test_k_weighting_matches_bs1770(self):
        """v6: the standard's 48 kHz filter. A 1 kHz stereo sine at -23 dBFS
        reads -23.0 LUFS (EBU Tech 3341, case 1); 100 Hz and 50 Hz read 1.83
        and 4.64 LU lower (the K curve: +0.70, -1.13 and -3.94 dB)."""
        from app import BabyNoiseEngineOptimized
        with _quiet():
            e = BabyNoiseEngineOptimized(spec=SpectrumSpec(slope_db_per_octave=-3.0),
                                         duration_str='30 sec', seed=1)
        t = np.arange(10 * e.sample_rate) / e.sample_rate
        readings = {}
        for hz in (1000.0, 100.0, 50.0):
            e.filter_states = {}
            e._init_lufs_state()
            tone = 10 ** (-23.0 / 20.0) * np.sin(2 * np.pi * hz * t)
            stereo = np.column_stack([tone, tone])
            for i in range(0, len(stereo), e.chunk_samples):
                e.update_lufs_measurement(stereo[i:i + e.chunk_samples])
            readings[hz] = e.calculate_final_lufs()
        self.assertAlmostEqual(readings[1000.0], -23.0, delta=0.05)
        self.assertAlmostEqual(readings[100.0] - readings[1000.0], -1.83, delta=0.05)
        self.assertAlmostEqual(readings[50.0] - readings[1000.0], -4.64, delta=0.05)

    def test_non_48k_sample_rate_raises(self):
        from app import BabyNoiseEngineOptimized
        for sr in (44100, 88200, 96000, 192000):
            with self.assertRaises(ValueError, msg=f'sr {sr}'):
                BabyNoiseEngineOptimized(noise_type='pink', duration_str='15 sec',
                                         sample_rate=sr)


class TestMatchParsing(unittest.TestCase):
    def _write(self, obj):
        fd, path = tempfile.mkstemp(suffix='.json')
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(obj, fh)
        self.addCleanup(os.unlink, path)
        return path

    def _result(self, name, lufs=-14.0):
        return {
            'file': name,
            'loudness': {'lufs_integrated': lufs},
            'stereo_correlation': {'broadband': 0.5, 'low': 0.6, 'mid': 0.5, 'high': 0.4},
            'spectral': {'slope_db_per_octave': -6.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -40.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }

    def test_single_object(self):
        t = load_match_target(self._write(self._result('solo.mp3')))
        self.assertEqual(t.name, 'solo.mp3')
        self.assertEqual(t.lufs, -14.0)
        self.assertEqual(t.correlation_bands, (0.6, 0.5, 0.4))

    def test_array_by_index(self):
        path = self._write([self._result('a.mp3'), self._result('b.mp3', -20.0)])
        t = load_match_target(path, index=1)
        self.assertEqual(t.name, 'b.mp3')
        self.assertEqual(t.lufs, -20.0)

    def test_array_by_substring(self):
        path = self._write([self._result('alpha.mp3'), self._result('beta.mp3')])
        t = load_match_target(path, substring='BETA')
        self.assertEqual(t.name, 'beta.mp3')

    def test_ambiguous_substring_lists_candidates(self):
        path = self._write([self._result('pink one.mp3'), self._result('pink two.mp3')])
        with self.assertRaises(ValueError) as ctx:
            load_match_target(path, substring='pink')
        self.assertIn('pink one.mp3', str(ctx.exception))
        self.assertIn('pink two.mp3', str(ctx.exception))

    def test_no_match_substring(self):
        path = self._write([self._result('alpha.mp3')])
        with self.assertRaises(ValueError):
            load_match_target(path, substring='zzz')

    def test_array_without_selector_errors(self):
        path = self._write([self._result('a.mp3'), self._result('b.mp3')])
        with self.assertRaises(ValueError):
            load_match_target(path)

    def test_index_out_of_range(self):
        path = self._write([self._result('a.mp3')])
        with self.assertRaises(ValueError):
            load_match_target(path, index=5)


def _quiet():
    """Context manager silencing the engine's progress prints."""
    import contextlib
    import io
    return contextlib.redirect_stdout(io.StringIO())


class TestBlendPowerPreservation(unittest.TestCase):
    """v5: the stereo blend never changes a channel's spectrum."""

    @staticmethod
    def _channel_power(sp):
        ind = 0.0 if sp._fir_ind is None else np.abs(np.fft.rfft(sp._fir_ind)) ** 2
        cl = np.abs(np.fft.rfft(sp._fir_common_l)) ** 2
        cr = cl if sp._fir_common_r is None \
            else np.abs(np.fft.rfft(sp._fir_common_r)) ** 2
        return cl + ind, cr + ind

    def test_per_band_targets_do_not_notch_the_spectrum(self):
        """Differing adjacent-band targets (incl. sign flips) leave both
        channels on the target curve; v4 notched up to -3 dB at 250 Hz/4 kHz."""
        spec = SpectrumSpec(slope_db_per_octave=-3.0)
        f = np.fft.rfftfreq(32768, 1.0 / FS)
        m = (f > 40) & (f < 16000)
        with _quiet():
            ref, _ = self._channel_power(
                SpectralProcessor(FS, spec.gain_db, correlation=0.0))
            # A sign flip puts a sqrt cusp in the blend weights where rho(f)
            # crosses zero; the finite FIR rounds it off, costing a few
            # hundredths of a dB there (0.07 dB measured for the double flip).
            for bands, tol_db in (((0.0, 0.5, -0.8), 0.05),
                                  ((0.0, 0.0, -1.0), 0.05),
                                  ((0.9, -0.6, 0.3), 0.1)):
                sp = SpectralProcessor(FS, spec.gain_db, correlation_bands=bands)
                for ch in self._channel_power(sp):
                    err = 10.0 * np.log10(ch[m] / ref[m])
                    self.assertLess(float(np.abs(err).max()), tol_db, msg=str(bands))


class TestCorrelationCalibrationReport(unittest.TestCase):
    """Issue 1: an unreachable correlation target is reported, not silent."""

    def test_unreachable_target_is_reported(self):
        import contextlib
        import io
        from presets import PRESETS, preset_gain_fn
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sp = SpectralProcessor(FS, preset_gain_fn(PRESETS['pink_deep']),
                                   correlation_bands=(0.0, 0.0, -0.8))
        self.assertGreater(sp.calibration_error, 0.05)
        self.assertIn('unreachable', buf.getvalue())
        self.assertIn('high-band', buf.getvalue())

    def test_catalog_targets_are_reachable(self):
        import contextlib
        import io
        from presets import PRESETS, preset_gain_fn
        for pid, p in PRESETS.items():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                sp = SpectralProcessor(
                    FS, preset_gain_fn(p), correlation=p.get('correlation', 0.0),
                    correlation_bands=p.get('correlation_bands'))
            self.assertLess(sp.calibration_error, 0.05, msg=pid)
            self.assertNotIn('unreachable', buf.getvalue(), msg=pid)

    def test_engine_exposes_prediction(self):
        from app import BabyNoiseEngineOptimized
        with _quiet():
            e = BabyNoiseEngineOptimized(preset='pink_deep', duration_str='15 sec')
        pred = e.predicted_correlations
        self.assertEqual(len(pred), 4)  # broadband, low, mid, high
        self.assertAlmostEqual(pred[3], e.correlation_bands[2], delta=0.05)


class TestStoredCorrections(unittest.TestCase):
    """Corrections are read-only data: a render applies the stored correction
    for its exact curve and records it in the file's metadata."""

    PRESET = 'white_dark'

    def test_engine_uses_the_store_it_is_given(self):
        from app import BabyNoiseEngineOptimized
        from spectrum import curve_fingerprint
        from presets import PRESETS, preset_gain_fn
        fp = curve_fingerprint(preset_gain_fn(PRESETS[self.PRESET]))
        store = {fp: {'centers': [float(c) for c in THIRD_OCTAVE_CENTERS],
                      'deltas': [1.0] * len(THIRD_OCTAVE_CENTERS)}}
        with _quiet():
            plain = BabyNoiseEngineOptimized(preset=self.PRESET, duration_str='15 sec',
                                             corrections={})
            fixed = BabyNoiseEngineOptimized(preset=self.PRESET, duration_str='15 sec',
                                             corrections=store)
        self.assertIsNone(plain.correction_tag)
        self.assertTrue(fixed.correction_tag.startswith(fp + ':'))
        # the correction changes the shaping curve: 1 dB hot -> 1 dB down
        f = np.array([100.0, 3000.0])
        base = preset_gain_fn(PRESETS[self.PRESET])
        np.testing.assert_allclose(
            fixed.spectral_processor.gain_db_fn(f) - base(f), -1.0, atol=0.05)
        np.testing.assert_allclose(plain.spectral_processor.gain_db_fn(f), base(f))

    def test_shipped_corrections_all_belong_to_a_preset(self):
        """Nothing writes corrections.json any more, so every entry must
        match a catalog curve - an orphan would never be applied."""
        from app import CORRECTIONS_PATH
        from spectrum import curve_fingerprint, load_corrections
        from presets import PRESETS, preset_gain_fn
        store = load_corrections(CORRECTIONS_PATH)
        fingerprints = {curve_fingerprint(preset_gain_fn(p)) for p in PRESETS.values()}
        self.assertTrue(store)
        self.assertEqual(set(store) - fingerprints, set())


class TestCliAndFileContract(unittest.TestCase):
    """Exit codes and the file contract: seed in name and metadata, exact
    length, no partial files."""

    def _main(self, argv):
        import app
        with _quiet():
            return app.main(argv)

    def test_invalid_input_exits_2(self):
        self.assertEqual(self._main(['--preset', 'does_not_exist']), 2)
        self.assertEqual(self._main(['--duration', 'soon']), 2)
        self.assertEqual(self._main(['--duration', '2 hours and a bit']), 2)
        self.assertEqual(self._main(['--save-preset', 'brown_x']), 2)  # needs --match
        self.assertEqual(self._main(['--slope', '-6', '--vary', '0.5']), 2)
        # values that used to crash after the whole analysis pass
        self.assertEqual(self._main(['--slope', '-3', '--band-boost', '432:2.5:0',
                                     '--duration', '15 s']), 2)
        self.assertEqual(self._main(['--slope', '-3', '--lowpass-knee', '0',
                                     '--duration', '15 s']), 2)

    def test_unprintable_match_name_does_not_fail_the_command(self):
        """A match entry named with a character the console code page lacks
        (U+29F8, as in the corpus) used to end in 'Input error', exit 2."""
        import contextlib
        import io
        from unittest import mock
        import app
        result = {
            'file': 'ADHD\u29f8ADD Relief.mp3',
            'loudness': {'lufs_integrated': -14.0},
            'stereo_correlation': {'broadband': 0.5, 'low': 0.5, 'mid': 0.5, 'high': 0.5},
            'spectral': {'slope_db_per_octave': -6.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -40.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }
        fd, path = tempfile.mkstemp(suffix='.json')
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(result, fh)
        self.addCleanup(os.unlink, path)
        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding='cp1252')   # strict by default
        with contextlib.redirect_stdout(console), \
                mock.patch.object(app, 'render_noise', return_value='x.flac'):
            code = app.main(['--match', path])
        console.flush()
        self.assertEqual(code, 0)
        self.assertIn(b'Match target: ADHD?ADD Relief.mp3', raw.getvalue())

    def test_default_filename_metadata_and_length(self):
        import soundfile as sf
        try:
            from mutagen.flac import FLAC
        except ImportError:
            FLAC = None
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            os.chdir(td)
            try:
                for seed in (77, 78):
                    self.assertEqual(self._main(
                        ['--preset', 'pink_thick', '--duration', '15 sec',
                         '--seed', str(seed)]), 0)
                names = sorted(os.listdir(td))
                self.assertEqual(names, [
                    'pink_thick_noise_15_sec_seed77_optimized.flac',
                    'pink_thick_noise_15_sec_seed78_optimized.flac'])  # no .part left
                self.assertEqual(sf.info(names[0]).frames, 15 * FS)
                if FLAC is not None:
                    tags = FLAC(names[0])
                    comment = tags['COMMENT'][0]
                    self.assertIn('Seed: 77', comment)
                    self.assertIn('Correction: ', comment)  # pink_thick has one
                    self.assertEqual(tags['ENCODER'][0], 'AudioEngine v6.0')
                    self.assertNotIn('DATE', tags)
            finally:
                os.chdir(cwd)

    def test_failed_render_leaves_no_file(self):
        from unittest import mock
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td:
            with _quiet():
                e = BabyNoiseEngineOptimized(noise_type='pink', duration_str='15 sec', seed=1)
                with mock.patch.object(e, '_apply_fades', side_effect=RuntimeError('boom')):
                    with self.assertRaises(RuntimeError):
                        e.generate_and_save_optimized(os.path.join(td, 'x.flac'))
            self.assertEqual(os.listdir(td), [])

    def test_default_seed_follows_the_preset(self):
        from app import BabyNoiseEngineOptimized
        with _quiet():
            seeds = [BabyNoiseEngineOptimized(preset=pid, noise_type='pink',
                                              duration_str='15 sec').base_seed
                     for pid in ('pink_deep', 'pink_classic_deep', 'pink_deep')]
        self.assertNotEqual(seeds[0], seeds[1])
        self.assertEqual(seeds[0], seeds[2])


class TestDurationParsing(unittest.TestCase):
    def test_accepted_forms(self):
        from app import BabyNoiseEngineOptimized as E
        for text, seconds in (('30 mins', 1800), ('1 hour', 3600), ('300 sec', 300),
                              ('1.5 hours', 5400), ('2 hours 30 mins', 9000),
                              ('1h30m', 5400), ('90s', 90), (' 12 Hours ', 43200)):
            self.assertAlmostEqual(E._parse_duration(text), seconds, msg=text)

    def test_rejected_forms(self):
        from app import BabyNoiseEngineOptimized as E
        for text in ('', 'soon', '30', '2 hours and a bit', '5 parsecs',
                     '0 mins', '13 hours', '12 hours 1 sec'):
            with self.assertRaises(ValueError, msg=text):
                E._parse_duration(text)


class TestLoudnessReporting(unittest.TestCase):
    """The render records the loudness it reached, and says so when the
    true-peak guard holds it below the target."""

    def _render(self, **kw):
        from app import BabyNoiseEngineOptimized
        with tempfile.TemporaryDirectory() as td, _quiet():
            e = BabyNoiseEngineOptimized(noise_type='pink', duration_str='15 sec',
                                         seed=2, **kw)
            e.generate_and_save_optimized(os.path.join(td, 'l.flac'))
        return e

    def test_normal_render_hits_target_without_warning(self):
        e = self._render()
        self.assertIsNone(e.render_warning)
        self.assertAlmostEqual(e.achieved_lufs, e.target_lufs_analyzer, delta=0.01)

    def test_guarded_render_reports_shortfall(self):
        e = self._render(target_lufs=-3.0)
        self.assertIsNotNone(e.render_warning)
        self.assertLess(e.achieved_lufs, -3.0)


class TestCustomPresetRefresh(unittest.TestCase):
    def test_refresh_adds_and_removes(self):
        import presets
        entry = {'bands': [[c, -40.0] for c in THIRD_OCTAVE_CENTERS],
                 'lufs': -16.0, 'correlation': 0.2, 'measured_slope': -3.0,
                 'description': 'unit test refresh'}
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'presets_custom.json')
            try:
                presets.save_custom_preset('unit_refresh', entry, path=path)
                presets.refresh_custom_presets(path)
                self.assertIn('unit_refresh', presets.PRESETS)
                with open(path, 'w', encoding='utf-8') as fh:
                    json.dump({}, fh)
                presets.refresh_custom_presets(path)
                self.assertNotIn('unit_refresh', presets.PRESETS)
                self.assertIn('white_dark', presets.PRESETS)
            finally:
                presets.refresh_custom_presets()  # back to the real file


class _WebCase(unittest.TestCase):
    """Flask test client with an empty task table; no render thread starts."""

    def setUp(self):
        import web_app
        self.web = web_app
        self.client = web_app.app.test_client()
        web_app.tasks.clear()
        self.addCleanup(web_app.tasks.clear)

    def _generate(self, **body):
        """POST /generate with the render thread stubbed out."""
        from unittest import mock
        with mock.patch.object(self.web.threading, 'Thread') as thread:
            r = self.client.post('/generate', json=body)
        return r, thread

    def _task(self, status='pending', age_s=0, **kw):
        from datetime import datetime, timedelta
        import uuid
        tid = str(uuid.uuid4())
        task = self.web.GenerationTask(tid, kw.pop('noise_type', 'pink'),
                                       kw.pop('duration_minutes', 1),
                                       kw.pop('seed', 7), **kw)
        task.status = status
        task.created_at = datetime.now() - timedelta(seconds=age_s)
        self.web.tasks[tid] = task
        return tid


class TestWebRequestValidation(_WebCase):
    def test_non_json_body_is_a_400(self):
        r = self.client.post('/generate', data='not json', content_type='text/plain')
        self.assertEqual(r.status_code, 400)
        r = self.client.post('/generate', json=['a', 'list'])
        self.assertEqual(r.status_code, 400)

    def test_invalid_fields_are_400_and_start_nothing(self):
        for body in ({'duration': 0}, {'duration': 721}, {'duration': 'soon'},
                     {'preset': 'does_not_exist'}, {'noise_type': 'green'},
                     {'seed': 'abc'}, {'correlation': 2}, {'correlation': 'wide'},
                     {'vary': 1.5}, {'vary': 'lots'}):
            r, thread = self._generate(**body)
            self.assertEqual(r.status_code, 400, msg=str(body))
            thread.assert_not_called()
        self.assertEqual(self.web.tasks, {})

    def test_valid_request_starts_one_task(self):
        r, thread = self._generate(preset='pink_deep', duration=15, seed=42,
                                   correlation=0.25, vary=0.3)
        self.assertEqual(r.status_code, 200)
        thread.assert_called_once()
        task = self.web.tasks[r.get_json()['task_id']]
        self.assertEqual((task.preset, task.noise_type, task.duration_minutes,
                          task.seed, task.correlation, task.vary),
                         ('pink_deep', 'pink', 15, 42, 0.25, 0.3))

    def test_seed_is_reported_as_the_engine_uses_it(self):
        """The engine masks seeds to 31 bits; the response, the task and
        therefore the filename carry that same effective value."""
        from app import BabyNoiseEngineOptimized
        for requested in (-1, 2 ** 31 + 5, 12345):
            with _quiet():
                effective = BabyNoiseEngineOptimized(
                    noise_type='pink', duration_str='15 sec', seed=requested).base_seed
            self.web.tasks.clear()
            r, _ = self._generate(noise_type='pink', seed=requested)
            self.assertEqual(r.get_json()['seed'], effective, msg=str(requested))
            self.assertEqual(self.web.tasks[r.get_json()['task_id']].seed, effective)

    def test_missing_seed_is_random_and_in_range(self):
        for seed in (None, '', 'random'):
            self.web.tasks.clear()
            r, _ = self._generate(noise_type='pink', seed=seed)
            self.assertTrue(0 <= r.get_json()['seed'] <= 0x7FFFFFFF)

    def test_busy_server_answers_429(self):
        limit = self.web.MAX_CONCURRENT_GENERATIONS
        for _ in range(limit):
            r, _t = self._generate(noise_type='pink')
            self.assertEqual(r.status_code, 200)
        r, thread = self._generate(noise_type='pink')
        self.assertEqual(r.status_code, 429)
        thread.assert_not_called()
        self.assertEqual(len(self.web.tasks), limit)


class TestWebWorker(_WebCase):
    def _run(self, engine_cls, **task_kw):
        from unittest import mock
        tid = self._task(**task_kw)
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(self.web, 'OUTPUTS_DIR', td), \
                mock.patch.object(self.web, 'BabyNoiseEngineOptimized', engine_cls), \
                mock.patch.object(self.web.traceback, 'print_exc'), _quiet():
            self.web.generate_noise_worker(tid)
        return self.web.tasks[tid]

    def test_completed_task_names_the_file_and_carries_the_warning(self):
        seen = {}

        class FakeEngine:
            render_warning = 'held below target'

            def __init__(self, **kw):
                seen.update(kw)

            def generate_and_save_optimized(self, path, progress_callback):
                seen['path'] = path
                progress_callback('Generating', 80)

        task = self._run(FakeEngine, noise_type='white', preset='white_dark',
                         duration_minutes=5, seed=7, vary=0.3)
        self.assertEqual(task.status, 'complete')
        self.assertEqual(task.progress, 100)
        self.assertRegex(task.filename,
                         r'^white_dark_5min_vary30_seed7_\d{8}_\d{6}_[0-9a-f]{8}\.flac$')
        self.assertEqual(os.path.basename(seen['path']), task.filename)
        self.assertEqual(task.warning, 'held below target')
        self.assertEqual((seen['preset'], seen['seed'], seen['vary'],
                          seen['duration_str']), ('white_dark', 7, 0.3, '5 mins'))

    def test_identical_requests_get_different_files(self):
        """Same preset, duration and seed in the same second must not share
        an output path (two renders may run at once)."""
        class FakeEngine:
            render_warning = None

            def __init__(self, **kw):
                pass

            def generate_and_save_optimized(self, path, progress_callback):
                pass

        names = {self._run(FakeEngine, preset='pink_deep', duration_minutes=15,
                           seed=7).filename for _ in range(5)}
        self.assertEqual(len(names), 5)

    def test_failed_render_reports_a_generic_error(self):
        class BrokenEngine:
            def __init__(self, **kw):
                raise RuntimeError('secret internal detail')

        task = self._run(BrokenEngine)
        self.assertEqual(task.status, 'error')
        self.assertEqual(task.error_message, 'Generation failed unexpectedly')
        self.assertIsNone(task.filename)


class TestWebProgressAndDownload(_WebCase):
    def test_progress_routes(self):
        self.assertEqual(self.client.get('/progress/nope').status_code, 404)
        tid = self._task(status='complete')
        r = self.client.get(f'/progress/{tid}')
        self.assertEqual(r.get_json()['status'], 'complete')
        # the stream sends the final state once and ends
        body = self.client.get(f'/progress-stream/{tid}').get_data(as_text=True)
        self.assertEqual(body.count('data: '), 1)
        self.assertEqual(json.loads(body[len('data: '):])['status'], 'complete')
        body = self.client.get('/progress-stream/nope').get_data(as_text=True)
        self.assertIn('Task not found', body)

    def test_presets_lists_the_catalog(self):
        listed = self.client.get('/presets').get_json()
        self.assertIn('white_dark', listed)
        self.assertIsInstance(listed['white_dark'], str)

    def test_download_serves_only_finished_flac_files(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(self.web, 'OUTPUTS_DIR', td):
            for name in ('done.flac', 'busy.flac.part', 'notes.txt'):
                with open(os.path.join(td, name), 'wb') as fh:
                    fh.write(b'x')
            r = self.client.get('/download/done.flac')
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.data, b'x')
            r.close()  # release the file before the temp dir is removed
            for name in ('busy.flac.part', 'notes.txt', 'missing.flac'):
                self.assertEqual(self.client.get(f'/download/{name}').status_code,
                                 404, msg=name)


class TestWebCleanup(_WebCase):
    def test_requires_the_admin_token(self):
        from unittest import mock
        with mock.patch.object(self.web, 'ADMIN_TOKEN', None):
            r = self.client.post('/cleanup', headers={'X-Admin-Token': 'anything'})
            self.assertEqual(r.status_code, 403)
        with mock.patch.object(self.web, 'ADMIN_TOKEN', 'tok'):
            self.assertEqual(self.client.post('/cleanup').status_code, 403)
            r = self.client.post('/cleanup', headers={'X-Admin-Token': 'wrong'})
            self.assertEqual(r.status_code, 403)

    def test_removes_old_files_and_finished_tasks_only(self):
        import time
        from unittest import mock
        two_hours = 2 * 3600
        running = self._task(status='generating', age_s=two_hours)
        queued = self._task(status='pending', age_s=two_hours)
        done_old = self._task(status='complete', age_s=two_hours)
        failed_old = self._task(status='error', age_s=two_hours)
        done_new = self._task(status='complete', age_s=60)
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(self.web, 'OUTPUTS_DIR', td), \
                mock.patch.object(self.web, 'ADMIN_TOKEN', 'tok'):
            old = time.time() - two_hours
            for name, aged in (('old.flac', True), ('new.flac', False),
                               ('.gitkeep', True)):
                path = os.path.join(td, name)
                with open(path, 'wb') as fh:
                    fh.write(b'x')
                if aged:
                    os.utime(path, (old, old))
            r = self.client.post('/cleanup', headers={'X-Admin-Token': 'tok'})
            self.assertEqual(r.get_json(), {'removed_files': 1, 'removed_tasks': 2})
            self.assertEqual(sorted(os.listdir(td)), ['.gitkeep', 'new.flac'])
        # a render still in flight keeps its task, however long it has run
        self.assertEqual(set(self.web.tasks), {running, queued, done_new})
        self.assertNotIn(done_old, self.web.tasks)
        self.assertNotIn(failed_old, self.web.tasks)


class TestCorpusLocation(unittest.TestCase):
    """mine_presets finds its corpus by folder, not by a fixed path."""

    def test_folder_argument_beats_environment(self):
        from unittest import mock
        import mine_presets
        with mock.patch.dict(os.environ, {'NOISE_CORPUS_DIR': 'from_env'}):
            self.assertEqual(mine_presets.corpus_sources()['white'],
                             os.path.join('from_env', 'white_noise_analysis.json'))
            self.assertEqual(mine_presets.corpus_sources('from_arg')['brown'],
                             os.path.join('from_arg', 'brown_noise_analysis.json'))

    def test_missing_corpus_is_a_clear_error(self):
        import mine_presets
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError) as ctx:
                mine_presets.load_corpus(td)
        self.assertIn('--corpus-dir', str(ctx.exception))
        self.assertIn('pink_noise_analysis.json', str(ctx.exception))

    def test_loads_the_three_families_from_a_folder(self):
        import mine_presets
        result = {
            'file': 'a.mp3',
            'loudness': {'lufs_integrated': -14.0},
            'stereo_correlation': {'broadband': 0.5, 'low': 0.6, 'mid': 0.5, 'high': 0.4},
            'spectral': {'slope_db_per_octave': -6.0},
            'third_octave_bands': [{'center_hz': c, 'level_dbfs': -40.0}
                                   for c in THIRD_OCTAVE_CENTERS],
        }
        with tempfile.TemporaryDirectory() as td:
            for name in mine_presets.CORPUS_FILES.values():
                with open(os.path.join(td, name), 'w', encoding='utf-8') as fh:
                    json.dump([result], fh)
            corpus = mine_presets.load_corpus(td)
        self.assertEqual(sorted(corpus), ['brown', 'pink', 'white'])
        self.assertEqual(corpus['pink'][0]['slope'], -6.0)
        self.assertEqual(corpus['pink'][0]['corr_bands'], (0.6, 0.5, 0.4))


if __name__ == '__main__':
    unittest.main()
