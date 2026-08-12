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

    def test_correction_curve_composes(self):
        base = SpectrumSpec(slope_db_per_octave=-3.0, hp_hz=0.0).gain_db
        corr = correction_curve([1000.0], [2.0])  # measured 2 dB hot at 1k
        combined = combine_curves(base, corr)
        f = np.array([1000.0])
        self.assertAlmostEqual(combined(f)[0], base(f)[0] - 2.0, places=1)


class TestSpectralProcessor(unittest.TestCase):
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
                e = BabyNoiseEngineOptimized(noise_type='pink', duration_str='8 sec',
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
                e = BabyNoiseEngineOptimized(noise_type='white', duration_str='5 sec',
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
        e = BabyNoiseEngineOptimized(noise_type='white', duration_str='2 sec',
                                     stereo_width=0.25)
        self.assertAlmostEqual(e.correlation, 0.75)
        e = BabyNoiseEngineOptimized(noise_type='white', duration_str='2 sec',
                                     stereo_width=0.0)
        self.assertAlmostEqual(e.correlation, 1.0)


class TestNoiseTypeAliases(unittest.TestCase):
    def test_noise_type_resolves_to_preset(self):
        from app import BabyNoiseEngineOptimized
        e = BabyNoiseEngineOptimized(noise_type='pink', duration_str='2 sec')
        self.assertEqual(e.mode, 'preset')
        self.assertEqual(e.preset_id, 'pink_textbook')
        e = BabyNoiseEngineOptimized(noise_type='white', duration_str='2 sec')
        self.assertEqual(e.mode, 'preset')
        self.assertEqual(e.preset_id, 'white_dark')
        e = BabyNoiseEngineOptimized(noise_type='brown', duration_str='2 sec')
        self.assertEqual(e.mode, 'preset')
        self.assertEqual(e.preset_id, 'brown_standard')

    def test_removed_kwargs_raise_typeerror(self):
        from app import BabyNoiseEngineOptimized
        for kw in ({'audience': 'baby'}, {'texture': 'raw'},
                   {'profile': 'standard'}, {'brown_variant': 'deep'}):
            with self.assertRaises(TypeError, msg=f"kwarg {kw} should be rejected"):
                BabyNoiseEngineOptimized(noise_type='pink', duration_str='2 sec', **kw)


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


if __name__ == '__main__':
    unittest.main()
