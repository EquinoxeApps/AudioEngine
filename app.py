#!/usr/bin/env python3
"""
AudioEngine - parametric, analysis-driven noise synthesis engine.

Spectral shaping is built around SpectrumSpec / measured gain curves (see
spectrum.py) applied by a streaming overlap-save FFT shaper with
correlation-controlled stereo blending. The downstream chain is unchanged:
two-pass BS.1770-4 LUFS targeting, 4x-oversampled true-peak limiting and
squared 5 s fades. 48 kHz / 24-bit stereo FLAC, deterministic per seed.
"""

import numpy as np
import soundfile as sf
import scipy.signal as signal
from scipy.signal import lfilter_zi
from scipy.ndimage import maximum_filter1d
from dataclasses import dataclass
import hashlib
import json
import os
import re

from spectrum import (SpectrumSpec, SpectralProcessor, curve_fingerprint,
                      load_corrections, apply_stored_correction,
                      THIRD_OCTAVE_CENTERS)

CORRECTIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'corrections.json')

# Bare noise families are aliases for the preset that matches what successful
# content of that family actually measures.
NOISE_PRESET_ALIASES = {
    'white': 'white_dark',
    'pink': 'pink_textbook',
    'brown': 'brown_standard',
}


def _spec_target_bands(spec, sample_rate):
    """Expected 1/3-octave band levels for a SpectrumSpec: the PSD response
    plus the band-bandwidth tilt (relative, 0 dB-anchored at 1 kHz)."""
    centers = np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64)
    levels = spec.gain_db(centers, sample_rate) + 10.0 * np.log10(centers / 1000.0)
    return list(zip(centers.tolist(), levels.tolist()))


def stable_seed(s: str) -> int:
    """Generate a stable seed from a string using SHA-256.

    Unlike Python's str.__hash__(), this produces consistent results
    across different Python sessions and machines (PYTHONHASHSEED independent).
    """
    return int.from_bytes(
        hashlib.sha256(s.encode("utf-8")).digest()[:8],
        "little"
    ) & 0x7FFFFFFF


@dataclass
class LimiterConfig:
    """Configuration for lookahead limiter"""
    sample_rate: int = 48000
    channels: int = 2
    threshold_db: float = -0.3  # dB below 0dBFS
    lookahead_ms: float = 5.0  # 5ms lookahead
    attack_ms: float = 0.5  # Fast attack
    release_ms: float = 50.0  # Smooth release

    def __post_init__(self):
        self.threshold_linear = 10 ** (self.threshold_db / 20)
        self.lookahead_samples = int(self.lookahead_ms * self.sample_rate / 1000)
        self.attack_coeff = np.exp(-1 / (self.attack_ms * self.sample_rate / 1000))
        self.release_coeff = np.exp(-1 / (self.release_ms * self.sample_rate / 1000))


class LookaheadLimiter:
    """Lookahead true-peak limiter using vectorized processing"""

    # Oversampling factor for true-peak detection and its resample_poly FIR
    # kernel (precomputed once - resample_poly would re-run firwin per call)
    OVERSAMPLE = 4

    def __init__(self, config: LimiterConfig):
        self.config = config
        self._resample_window = signal.firwin(
            2 * 10 * self.OVERSAMPLE + 1, 1.0 / self.OVERSAMPLE,
            window=('kaiser', 5.0)).astype(np.float32)
        # State variables are initialized lazily in process() on first use

    def process(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Process audio chunk with vectorized lookahead limiting"""
        num_samples = len(audio_chunk)

        # Initialize state on first use (float32: keeps the 4x-oversampled
        # true-peak path - the biggest array in the limiter - in float32)
        if not hasattr(self, 'lookahead_buffer'):
            self.lookahead_buffer = np.zeros((self.config.lookahead_samples, self.config.channels),
                                             dtype=np.float32)

        # Combine lookahead buffer with new audio
        combined = np.vstack([self.lookahead_buffer, audio_chunk.astype(np.float32)])

        # Extract delayed output (first num_samples from combined buffer)
        delayed_output = combined[:num_samples]

        # Update lookahead buffer for next chunk
        self.lookahead_buffer = combined[num_samples:num_samples + self.config.lookahead_samples]

        # Vectorized peak detection using sliding window maximum
        peaks = self._find_lookahead_peaks_vectorized(combined, num_samples)

        # Vectorized gain reduction calculation
        gain_reductions = self._calculate_gain_reduction_vectorized(peaks)

        # Vectorized envelope smoothing
        envelope = self._apply_envelope_vectorized(gain_reductions)

        # Apply gain envelope to delayed signal
        output = delayed_output * envelope[:, np.newaxis]

        return output

    def _find_lookahead_peaks_vectorized(self, combined_buffer: np.ndarray, num_samples: int) -> np.ndarray:
        """Vectorized forward-looking TRUE-PEAK detection.

        The buffer is oversampled 4x so intersample peaks are caught (BS.1770
        style), then a sliding-window maximum in the oversampled domain gives
        each output sample the true peak of the lookahead window ahead of it.
        """
        # Oversample each channel 4x to reveal intersample peaks
        oversampled = signal.resample_poly(combined_buffer, self.OVERSAMPLE, 1,
                                           axis=0, window=self._resample_window)

        # Take the absolute maximum across channels
        abs_signal = np.abs(oversampled).max(axis=1) if oversampled.ndim > 1 else np.abs(oversampled)

        # Sliding window maximum in the oversampled domain; same lookahead
        # duration, so the window is 4x wider in samples.
        # origin parameter shifts the window to be forward-looking (true lookahead)
        # origin=-(L-1)//2 shifts window toward higher indices (future samples)
        L = self.config.lookahead_samples * self.OVERSAMPLE
        all_peaks = maximum_filter1d(abs_signal, size=L,
                                     origin=-(L - 1) // 2,
                                     mode='constant', cval=0.0)

        # Reduce to base rate: each output sample gets the max of its 4
        # oversampled positions (reshape trick requires a multiple of 4, and
        # resample_poly guarantees 4x the input length)
        base_peaks = all_peaks.reshape(-1, 4).max(axis=1)

        # Return only the peaks corresponding to the output samples
        return base_peaks[:num_samples]

    def _calculate_gain_reduction_vectorized(self, peaks: np.ndarray) -> np.ndarray:
        """Vectorized gain reduction: unity up to the ceiling, then exactly
        enough reduction to land the peak on it. The curve is continuous at
        the threshold (gain 1.0 there) and never exceeds unity; the
        attack/release envelope does the smoothing in time."""
        gains = np.ones_like(peaks)
        over = peaks > self.config.threshold_linear
        gains[over] = self.config.threshold_linear / peaks[over]
        return gains

    def _apply_envelope_vectorized(self, gain_reductions: np.ndarray) -> np.ndarray:
        """Attack/release envelope smoothing via segment-wise vectorized IIR filtering"""
        # Initialize previous envelope if needed
        if not hasattr(self, 'prev_envelope'):
            self.prev_envelope = 1.0

        # Prepare gain reductions with previous value prepended
        extended_gains = np.concatenate(([self.prev_envelope], gain_reductions))

        # Detect attack vs release (comparing each sample to previous)
        is_attacking = extended_gains[1:] < extended_gains[:-1]

        # Find where attack/release state changes
        state_changes = np.where(np.diff(np.concatenate(([False], is_attacking))))[0]

        # Add start and end indices
        segment_bounds = np.concatenate(([0], state_changes, [len(gain_reductions)]))

        # Process each segment with vectorized filter
        envelope = np.empty_like(gain_reductions)
        prev_val = self.prev_envelope

        for i in range(len(segment_bounds) - 1):
            start_idx = segment_bounds[i]
            end_idx = segment_bounds[i + 1]

            if start_idx >= end_idx:
                continue

            segment = gain_reductions[start_idx:end_idx]

            # Attack when the envelope must FALL to reach this segment's target
            # (fast, prevents overshoot); release when it can rise (smooth recovery).
            # NOTE: comparing the target to the current envelope (prev_val), not
            # to the previous target sample - a constant target below the envelope
            # is still an attack condition.
            if segment[0] < prev_val:
                coeff = self.config.attack_coeff
            else:
                coeff = self.config.release_coeff

            # Vectorized IIR filter: y[n] = (1-coeff)*x[n] + coeff*y[n-1]
            # Using lfilter for true vectorization
            b = np.array([1.0 - coeff])
            a = np.array([1.0, -coeff])

            # Set initial conditions based on previous value
            zi = signal.lfilter_zi(b, a) * prev_val

            # Apply filter
            segment_envelope, zf = signal.lfilter(b, a, segment, zi=zi)
            envelope[start_idx:end_idx] = segment_envelope

            # Update previous value for next segment
            prev_val = segment_envelope[-1] if len(segment_envelope) > 0 else prev_val

        self.prev_envelope = envelope[-1] if len(envelope) > 0 else self.prev_envelope
        return envelope

    def reset(self) -> None:
        """Reset limiter state"""
        if hasattr(self, 'lookahead_buffer'):
            self.lookahead_buffer[:] = 0.0
        self.prev_envelope = 1.0

    def get_latency_samples(self) -> int:
        """Get the latency introduced by the lookahead buffer"""
        return self.config.lookahead_samples


class BabyNoiseEngineOptimized:
    """Audio engine for generating parametric / preset / matched noise.

    Modes (first match wins):
      match_target: reproduce a measured analyzer result (see match.py)
      preset:       named preset from presets.py (SpectrumSpec + LUFS + corr)
      spec:         explicit SpectrumSpec (parametric mode)
      (fallback):   bare noise_type is an alias for its preset
                    (see NOISE_PRESET_ALIASES), so it renders as 'preset'
    """

    # Class constants
    # 48 kHz only: the BS.1770 K-weighting biquads are 48 kHz constants, and
    # production renders are 48 kHz; admitting other rates would meter wrong.
    SUPPORTED_SAMPLE_RATES = [48000]
    SUPPORTED_BIT_DEPTHS = [24]  # FLAC max is 24-bit; the 16-bit path is gone
    SUPPORTED_NOISE_TYPES = ['white', 'pink', 'brown']
    MAX_DURATION_HOURS = 12  # Safety limit

    # Optimized chunk size for processing (1 second of audio)
    # This balances memory usage with processing efficiency
    CHUNK_DURATION = 1.0  # seconds

    # Fade-in/out duration at the file boundaries, and the minimum render
    # duration (2 x fade + margin) that keeps the fades meaningful.
    FADE_SECONDS = 5.0
    MIN_DURATION_SECONDS = 15.0

    # Pass-1 loudness analysis cap: the noise is stationary, so the LUFS
    # measurement converges within minutes. Renders longer than
    # PASS1_CAP_MIN_SECONDS analyze only the first PASS1_ANALYSIS_SECONDS and
    # add PASS1_TAIL_MARGIN_DB of Gaussian-tail peak-growth allowance to the
    # gain guard (the true-peak limiter covers the rest). This slightly
    # changes the chosen gain vs measuring the full duration (v4 policy).
    PASS1_CAP_MIN_SECONDS = 20 * 60
    PASS1_ANALYSIS_SECONDS = 10 * 60
    PASS1_TAIL_MARGIN_DB = 1.0

    def __init__(self, noise_type='white', duration_str='1 hour', sample_rate=48000, bit_depth=24,
                 peak_limit_dbfs=-1.0, target_lufs=None, stereo_width=None, seed=None,
                 spec=None, preset=None, match_target=None, correlation=None,
                 correlation_bands=None, vary=None, corrections=None):
        if sample_rate not in self.SUPPORTED_SAMPLE_RATES:
            raise ValueError(f"Unsupported sample rate: {sample_rate}")
        if bit_depth not in self.SUPPORTED_BIT_DEPTHS:
            raise ValueError(f"Unsupported bit depth: {bit_depth}")

        self.vary = float(vary) if vary else 0.0
        if not (0.0 <= self.vary <= 1.0):
            raise ValueError(f"vary must be in [0, 1], got {vary}")
        if self.vary > 0 and (match_target is not None or spec is not None):
            raise ValueError("vary applies to presets only, not match or spec mode")

        self.noise_type = noise_type.lower()
        self.duration_seconds = self._parse_duration(duration_str)
        if self.duration_seconds < self.MIN_DURATION_SECONDS:
            raise ValueError(
                f"Duration must be at least {self.MIN_DURATION_SECONDS:g} seconds "
                f"(2 x {self.FADE_SECONDS:g} s fades plus margin); got {duration_str!r}")
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth
        self.channels = 2  # Stereo
        self.peak_limit_dbfs = peak_limit_dbfs

        # --- Resolve the spectral target and stereo correlation ------------
        # correlation: target interchannel rho in [-1, 1]. The legacy
        # stereo_width scalar maps linearly: width 0 -> rho 1, width 1 -> rho 0.
        lufs_default = -14.0
        corr = correlation
        corr_bands = correlation_bands
        render_lufs_offset = 0.0
        expected_bands = None
        slope_target = None

        if match_target is None and preset is None and spec is None:
            # Bare noise family: alias to its preset and render in preset mode
            if self.noise_type not in self.SUPPORTED_NOISE_TYPES:
                raise ValueError(f"Unsupported noise type: {noise_type}")
            preset = NOISE_PRESET_ALIASES[self.noise_type]

        # Deterministic seed. The default hashes the resolved target (stable
        # SHA-256, not str.__hash__), so two presets of one family do not
        # share a noise realization when no seed is given.
        if seed is not None:
            self.base_seed = int(seed) & 0x7FFFFFFF
        else:
            if match_target is not None:
                ident = f"match:{match_target.name}"
            elif preset is not None:
                ident = f"preset:{preset}"
            else:
                ident = f"spec:{spec!r}"
            self.base_seed = stable_seed(
                f"{ident}|{duration_str}|{sample_rate}|{bit_depth}")
        self.rng = np.random.default_rng(self.base_seed)

        # Closed-loop correction store: the file by default; verification
        # passes a working copy so unconfirmed corrections never reach disk.
        store = corrections if corrections is not None \
            else load_corrections(CORRECTIONS_PATH)
        correction_fp = None  # fingerprint whose stored correction is applied

        if match_target is not None:
            self.mode = 'match'
            gain_fn = match_target.curve_fn
            lufs_default = match_target.lufs
            if corr is None:
                corr = match_target.correlation
            if corr_bands is None:
                corr_bands = match_target.correlation_bands
            self.match_name = match_target.name
            expected_bands = match_target.source_bands
            slope_target = match_target.slope
        elif preset is not None:
            from presets import PRESETS, preset_gain_fn
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset: {preset}. "
                                 f"Available: {', '.join(sorted(PRESETS))}")
            self.mode = 'preset'
            p = PRESETS[preset]
            self.preset_id = preset
            # The noise family follows the preset (metadata, filenames)
            self.noise_type = preset.split('_')[0]
            # render_lufs_offset compensates the analyzer-vs-engine meter bias
            # seen on extreme sub-heavy content; it composes into the render
            # target only, never into the analyzer-facing gate value.
            render_lufs_offset = p.get('render_lufs_offset', 0.0)
            if self.vary > 0:
                # Seeded variation: sample_variation composes the stored
                # correction FIRST, then the perturbation; varied curves get
                # no stored corrections of their own (skipped below).
                from variation import sample_variation, predict_fitted_slope
                gain_fn, v_lufs, v_corr, v_corr_bands, expected_bands = \
                    sample_variation(preset, self.base_seed, self.vary,
                                     corrections=store)
                base_fp = curve_fingerprint(preset_gain_fn(p))
                if base_fp in store:
                    correction_fp = base_fp
                lufs_default = v_lufs
                if corr is None:
                    corr = v_corr
                if corr_bands is None:
                    corr_bands = v_corr_bands
                # The slope gate checks the predicted analyzer fit of the
                # sampled curve (no stored correction is composed in vary mode).
                slope_target = predict_fitted_slope(gain_fn)
            else:
                gain_fn = preset_gain_fn(p)
                lufs_default = p['lufs']
                if corr is None:
                    corr = p.get('correlation', 0.0)
                if corr_bands is None:
                    corr_bands = p.get('correlation_bands')
                # Presets are tuned so the *render* measures this slope, so
                # the slope check is always enforced for presets.
                slope_target = p.get('measured_slope')
                if 'bands' in p:
                    # Band-curve preset: the source measurement is the target,
                    # exactly as in match mode.
                    expected_bands = [(float(c), float(l)) for c, l in p['bands']]
                else:
                    expected_bands = _spec_target_bands(p['spec'], self.sample_rate)
        else:  # spec
            self.mode = 'spec'
            gain_fn = spec.gain_db
            if corr is None:
                corr = 0.0
            expected_bands = _spec_target_bands(spec, self.sample_rate)
            # For raw spec mode, the fitted-slope check is only meaningful
            # for a clean power law
            if spec.lowpass_knee_hz is None and not spec.band_boosts:
                slope_target = spec.slope_db_per_octave

        # An explicit broadband correlation overrides any per-band structure
        # coming from the preset / match target / variation - SpectralProcessor
        # ignores the broadband value whenever per-band values exist, so the
        # bands must be cleared for the override to take effect (the legacy
        # stereo_width path below shows the same semantics).
        if correlation is not None and correlation_bands is None:
            corr_bands = None

        # Explicit legacy stereo_width overrides everything (warn-but-work)
        if stereo_width is not None:
            corr = 1.0 - max(0.0, min(1.0, stereo_width))
            corr_bands = None
            print(f"NOTE: stereo_width is legacy; mapped width {stereo_width:.2f} -> "
                  f"correlation rho={corr:.2f} (linear)")

        self.stereo_width = stereo_width  # kept for metadata/compat
        self.correlation = corr if corr is not None else 0.0
        self.correlation_bands = corr_bands

        # Every user-requested LUFS (--lufs / API target_lufs) is
        # analyzer-facing: the engine renders at (requested + render_lufs_offset)
        # and verification gates the requested value. One composition point.
        self.render_lufs_offset = render_lufs_offset
        self.target_lufs_analyzer = target_lufs if target_lufs is not None else lufs_default
        self.target_lufs = self.target_lufs_analyzer + render_lufs_offset

        # Apply a stored closed-loop correction for this exact curve, if present.
        # Varied curves skip this: sample_variation already composed the base
        # preset's correction, and varied fingerprints are never stored.
        if self.vary > 0:
            self.curve_fingerprint = curve_fingerprint(gain_fn)
        else:
            gain_fn, self.curve_fingerprint, had_correction = apply_stored_correction(gain_fn, store)
            if had_correction:
                correction_fp = self.curve_fingerprint
                print(f"Applying stored spectral correction {self.curve_fingerprint}")
        # Recorded in the file metadata: which calibration shaped this render
        # (fingerprint + a short hash of its deltas), or None.
        self.correction_tag = None
        if correction_fp is not None:
            deltas = '|'.join(f'{d:.4f}' for d in store[correction_fp]['deltas'])
            self.correction_tag = (
                f"{correction_fp}:"
                f"{hashlib.sha256(deltas.encode('utf-8')).hexdigest()[:8]}")

        # The analyzer-facing expectation for this exact configuration,
        # resolved once here; match.py's verifier reads it instead of
        # re-deriving targets per mode.
        self.analysis_target = {
            'bands': expected_bands,
            'lufs': self.target_lufs_analyzer,
            'correlation': self.correlation,
            'correlation_bands': self.correlation_bands,
            'slope': slope_target,
        }

        # --- Basic sizing ---------------------------------------------------
        self.total_samples = int(self.duration_seconds * self.sample_rate)
        self.chunk_samples = int(self.CHUNK_DURATION * self.sample_rate)

        # Filter state dict for the remaining IIR stages (LUFS K-weighting)
        self.filter_states = {}

        # K-weighting filters for LUFS
        self.lufs_pre_b = np.array([1.53260026327012, -2.65041135748730, 1.16904917595255])
        self.lufs_pre_a = np.array([1.0, -1.66375098226575, 0.71265752994786])
        self.lufs_rlb_b = np.array([1.0, -2.0, 1.0])
        self.lufs_rlb_a = np.array([1.0, -1.98998479513207, 0.98999499812227])

        # The streamed spectral shaper + correlation blender
        self.spectral_processor = SpectralProcessor(
            self.sample_rate, gain_fn,
            correlation=self.correlation,
            correlation_bands=self.correlation_bands)
        # What the shaper predicts the analyzer will read (broadband, low,
        # mid, high) - differs from the targets when one is unreachable.
        self.analysis_target['correlation_predicted'] = \
            self.spectral_processor.predicted_correlations

        # Set by the render: loudness actually reached, and a human-readable
        # note when the true-peak guard held the gain below the target.
        self.achieved_lufs = None
        self.render_warning = None

        # Processing block size, decoupled from the 1-second RNG draws:
        # n_fft - (fir_len - 1) with n_fft = 4 * fir_len, so every shaper FFT
        # runs at full utilization (~2x shaper throughput vs 1 s chunks).
        self.block_samples = 3 * self.spectral_processor.fir_len + 1

        # Initialize LUFS measurement state with ring buffer (prevents O(n²) memory growth)
        self._init_lufs_state()

        # Initialize lookahead limiter
        limiter_config = LimiterConfig(
            sample_rate=self.sample_rate,
            channels=self.channels,
            threshold_db=self.peak_limit_dbfs,
            lookahead_ms=5.0,
            attack_ms=0.5,
            release_ms=50.0
        )
        self.lookahead_limiter = LookaheadLimiter(limiter_config)
        print(f"Using lookahead limiter with {limiter_config.lookahead_ms}ms lookahead (true-peak, 4x oversampled)")
        lufs_note = (f" (analyzer-facing {self.target_lufs_analyzer:.1f})"
                     if self.render_lufs_offset else "")
        print(f"Mode: {self.mode}, target {self.target_lufs:.1f} LUFS{lufs_note}"
              + (f", vary {self.vary:.2f}" if self.vary > 0 else ""))
        if self.correlation_bands is not None:
            lo, mid, hi = self.correlation_bands
            print(f"Correlation targets: low={lo:.2f} mid={mid:.2f} high={hi:.2f}")
        else:
            print(f"Correlation target: rho={self.correlation:.2f}")

    _DURATION_UNITS = {'h': 3600.0, 'hr': 3600.0, 'hrs': 3600.0,
                       'hour': 3600.0, 'hours': 3600.0,
                       'm': 60.0, 'min': 60.0, 'mins': 60.0,
                       'minute': 60.0, 'minutes': 60.0,
                       's': 1.0, 'sec': 1.0, 'secs': 1.0,
                       'second': 1.0, 'seconds': 1.0}
    _DURATION_PART = re.compile(r'\s*(\d+(?:\.\d+)?)\s*([a-z]+)\s*')

    @classmethod
    def _parse_duration(cls, duration_str):
        """Parse a duration string to seconds.

        One or more '<number> <unit>' parts are summed ('30 mins',
        '1.5 hours', '2 hours 30 mins', '90s'); anything left over is an
        error, so no part of the request is silently dropped."""
        text = str(duration_str).lower().strip()
        total = 0.0
        pos = 0
        while pos < len(text):
            m = cls._DURATION_PART.match(text, pos)
            if not m or m.group(2) not in cls._DURATION_UNITS:
                raise ValueError(
                    f"Invalid duration format: {duration_str!r}. Use e.g. "
                    "'30 mins', '2 hours', '90 sec' or '2 hours 30 mins'")
            total += float(m.group(1)) * cls._DURATION_UNITS[m.group(2)]
            pos = m.end()
        if pos == 0:
            raise ValueError(f"Invalid duration format: {duration_str!r}")
        if total <= 0 or total > cls.MAX_DURATION_HOURS * 3600:
            raise ValueError(
                f"Invalid duration {duration_str!r}: must be more than 0 and "
                f"at most {cls.MAX_DURATION_HOURS} hours")
        return total

    def _init_lufs_state(self):
        """Initialize or reset LUFS measurement state"""
        momentary_window_samples = int(0.4 * self.sample_rate)
        hop_samples = int(0.1 * self.sample_rate)
        # The ring must hold a full 400 ms window PLUS the largest block that
        # can arrive before windows are drained; anything smaller silently
        # discards unmeasured hops (v3 dropped one 100 ms hop per 1 s chunk).
        lufs_buffer_size = momentary_window_samples + self.block_samples

        self.lufs_state = {
            'k_weighted_power': [],
            'ungated_powers': [],
            'total_samples': 0,
            'sample_buffer': np.zeros((lufs_buffer_size, self.channels), dtype=np.float64),
            'buffer_write_idx': 0,
            'buffer_valid_samples': 0,
            'buffer_size': lufs_buffer_size,
            'momentary_window_samples': momentary_window_samples,
            'hop_samples': hop_samples
        }

    def _draw_source(self, n):
        """Draw the raw 3-source noise for n samples (shared bed + one
        independent stream per channel). The RNG stream is the v3 pattern:
        one standard_normal((n, 3)) draw per 1-second chunk, in order."""
        src = self.rng.standard_normal(size=(n, 3))
        src *= 0.1  # -20 dB headroom; absolute level is set by LUFS targeting
        return src

    def _generate_blocks(self, n_samples):
        """Yield (block, global_start) of shaped stereo noise.

        Noise is DRAWN in the 1-second RNG pattern (the v3 stream, unchanged)
        but SHAPED in blocks of self.block_samples, aligned to the shaper's
        FFT (n_fft - (fir_len - 1)): ~2x FFT utilization vs 1 s chunks.
        Overlap-save makes the shaper output sample-exact regardless of where
        block boundaries fall, and the downstream stages (fades, meter,
        limiter) are all streaming/position-based, so the block size is an
        internal detail.
        """
        block = self.block_samples
        buf = np.empty((block + self.chunk_samples, 3))
        fill = drawn = emitted = 0
        while emitted < n_samples:
            while fill < block and drawn < n_samples:
                n = min(self.chunk_samples, n_samples - drawn)
                buf[fill:fill + n] = self._draw_source(n)
                fill += n
                drawn += n
            m = min(fill, block)
            if m == 0:
                break
            out = self.spectral_processor.process(
                buf[:m, 0], buf[:m, 1], buf[:m, 2]).astype(np.float32)
            fill -= m
            if fill:
                buf[:fill] = buf[m:m + fill]
            yield out, emitted
            emitted += m

    def reset_for_pass(self, pass_num):
        """Reset state for a new pass"""
        self.filter_states = {}

        # Reset LUFS ring buffer
        self._init_lufs_state()

        # Reset the spectral shaper's overlap tails
        self.spectral_processor.reset()

        # Use deterministic seed that changes between passes
        seed = (self.base_seed + pass_num * 1_000_000) & 0x7FFFFFFF
        self.rng = np.random.default_rng(seed)

        # Reset lookahead limiter
        self.lookahead_limiter.reset()

    def _finalize_chunk(self, chunk_cpu: np.ndarray) -> np.ndarray:
        """Final stage: true-peak limiting, clamp."""
        chunk_cpu = np.asarray(chunk_cpu, dtype=np.float32)

        if chunk_cpu.ndim == 1:
            chunk_cpu = chunk_cpu[:, None]
        if chunk_cpu.shape[1] != self.channels:
            chunk_cpu = chunk_cpu[:, :self.channels]

        # True-peak (4x oversampled) limiting AFTER gain normalization
        chunk_cpu = self.lookahead_limiter.process(chunk_cpu)

        return np.clip(chunk_cpu, -1.0, 1.0)

    def update_lufs_measurement(self, audio_chunk):
        """Update LUFS measurement state with new chunk (BS.1770-4 compliant) using ring buffer"""
        audio_cpu = np.asarray(audio_chunk, dtype=np.float64)

        # Apply K-weighting
        k_weighted = np.zeros_like(audio_cpu, dtype=np.float64)
        for ch in range(self.channels):
            ch_data = audio_cpu[:, ch]

            if 'lufs_pre' not in self.filter_states:
                self.filter_states['lufs_pre'] = {}
                self.filter_states['lufs_rlb'] = {}

            if ch not in self.filter_states['lufs_pre']:
                self.filter_states['lufs_pre'][ch] = lfilter_zi(self.lufs_pre_b, self.lufs_pre_a) * ch_data[0]
                self.filter_states['lufs_rlb'][ch] = lfilter_zi(self.lufs_rlb_b, self.lufs_rlb_a) * ch_data[0]

            temp, self.filter_states['lufs_pre'][ch] = \
                signal.lfilter(self.lufs_pre_b, self.lufs_pre_a, ch_data, zi=self.filter_states['lufs_pre'][ch])
            k_weighted[:, ch], self.filter_states['lufs_rlb'][ch] = \
                signal.lfilter(self.lufs_rlb_b, self.lufs_rlb_a, temp, zi=self.filter_states['lufs_rlb'][ch])

        # Write to ring buffer
        buf = self.lufs_state['sample_buffer']
        buf_size = self.lufs_state['buffer_size']
        write_idx = self.lufs_state['buffer_write_idx']
        chunk_len = len(k_weighted)

        # Handle wrap-around writes
        if write_idx + chunk_len <= buf_size:
            buf[write_idx:write_idx + chunk_len] = k_weighted
        else:
            first_part = buf_size - write_idx
            buf[write_idx:] = k_weighted[:first_part]
            buf[:chunk_len - first_part] = k_weighted[first_part:]

        self.lufs_state['buffer_write_idx'] = (write_idx + chunk_len) % buf_size
        self.lufs_state['buffer_valid_samples'] = min(
            self.lufs_state['buffer_valid_samples'] + chunk_len,
            buf_size
        )

        # Process complete 400ms windows
        win_samples = self.lufs_state['momentary_window_samples']
        hop_samples = self.lufs_state['hop_samples']
        valid = self.lufs_state['buffer_valid_samples']

        while valid >= win_samples:
            read_start = (self.lufs_state['buffer_write_idx'] - valid) % buf_size

            # Extract window (handle wrap-around)
            if read_start + win_samples <= buf_size:
                window = buf[read_start:read_start + win_samples]
            else:
                first_part = buf_size - read_start
                window = np.vstack([buf[read_start:], buf[:win_samples - first_part]])

            channel_powers = np.mean(window ** 2, axis=0)
            total_power = np.sum(channel_powers)

            if total_power > 0:
                self.lufs_state['ungated_powers'].append(total_power)
                momentary_lufs = -0.691 + 10 * np.log10(total_power)

                if momentary_lufs > -70:
                    self.lufs_state['k_weighted_power'].append(total_power)

            valid -= hop_samples

        self.lufs_state['buffer_valid_samples'] = valid
        self.lufs_state['total_samples'] += chunk_len

    def calculate_final_lufs(self):
        """Calculate final LUFS from accumulated measurements with BS.1770-4 two-stage gating"""
        powers = np.array(self.lufs_state['k_weighted_power'])

        if len(powers) == 0:
            ungated = self.lufs_state.get('ungated_powers', [])
            if len(ungated) == 0:
                print("WARNING: No LUFS measurements collected!")
                return -70.0

            powers = np.array(ungated)
            mean_power = np.mean(powers)
            if mean_power > 0:
                return -0.691 + 10 * np.log10(mean_power)
            return -70.0

        abs_gated_mean = np.mean(powers)
        if abs_gated_mean <= 0:
            return -70.0

        relative_threshold = abs_gated_mean * (10 ** (-10 / 10))
        gated_powers = powers[powers > relative_threshold]

        if len(gated_powers) == 0:
            return -70.0

        final_mean = np.mean(gated_powers)
        return -0.691 + 10 * np.log10(final_mean)

    def _apply_fades(self, chunk: np.ndarray, chunk_start: int) -> np.ndarray:
        """Apply 5-second squared fade-in/out at file boundaries to prevent clicks.

        The ramps are a function of GLOBAL sample position (first and last
        FADE_SECONDS of total_samples), so they span chunk boundaries and are
        identical in both passes - keeping the pass-1 loudness measurement
        consistent with the final output."""
        n = len(chunk)
        fade_n = int(self.FADE_SECONDS * self.sample_rate)
        chunk_end = chunk_start + n

        if chunk_start < fade_n:  # fade-in over [0, fade_n)
            i1 = min(chunk_end, fade_n)
            ramp = (np.arange(chunk_start, i1) / fade_n) ** 2
            chunk[:i1 - chunk_start] *= ramp[:, np.newaxis]

        fade_out_start = self.total_samples - fade_n
        if chunk_end > fade_out_start:  # fade-out over [total - fade_n, total)
            i0 = max(chunk_start, fade_out_start)
            ramp = ((self.total_samples - np.arange(i0, chunk_end)) / fade_n) ** 2
            chunk[i0 - chunk_start:] *= ramp[:, np.newaxis]

        return chunk

    def generate_and_save_optimized(self, filename, progress_callback=None):
        """Generate and save audio using two-pass processing for accurate LUFS"""

        # If filename is just a name (no directory), use current working directory
        # If filename is a full path, use it as-is
        if os.path.dirname(filename):
            output_path = filename
        else:
            output_path = os.path.join(os.getcwd(), filename)

        # Ensure .flac extension
        if not output_path.endswith('.flac'):
            output_path += '.flac'

        # Security: validate the basename
        basename = os.path.basename(output_path)
        if not basename or basename.startswith('.'):
            raise ValueError("Invalid filename")

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        # Render to a temp name and move it into place only once complete,
        # so an interrupted render never leaves a truncated file that looks
        # finished at the final path.
        tmp_path = output_path + '.part'
        try:
            self._render_to(tmp_path, progress_callback)
            os.replace(tmp_path, output_path)
        except BaseException:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

        print(f"\nTarget LUFS: {self.target_lufs:.1f}"
              + (f" (analyzer-facing {self.target_lufs_analyzer:.1f})"
                 if self.render_lufs_offset else ""))
        if self.render_warning:
            print(f"WARNING: {self.render_warning}")
        print(f"Audio saved: {output_path}")
        if progress_callback:
            progress_callback("Complete", 100)

    def _render_to(self, output_path, progress_callback=None):
        """Two-pass render (analysis, then generation) into output_path."""

        def report_progress(stage, percent):
            if progress_callback:
                progress_callback(stage, percent)

        what = (self.preset_id if self.mode == 'preset'
                else self.match_name if self.mode == 'match'
                else f'{self.noise_type} noise')
        print(f"\nGenerating {self.duration_seconds/60:.1f} minutes of {what} ({self.mode} mode)...")
        print(f"Sample rate: {self.sample_rate} Hz, Bit depth: {self.bit_depth}-bit")

        # ================================================================
        # PASS 1: Analysis - Generate and measure LUFS without writing
        # ================================================================
        print("Pass 1: Analyzing loudness...")
        self.reset_for_pass(1)

        analysis_samples = self.total_samples
        if self.duration_seconds > self.PASS1_CAP_MIN_SECONDS:
            # Stationary noise converges in minutes; analyzing more only
            # burns CPU (F10b). The Gaussian-tail peak growth past this point
            # is covered by PASS1_TAIL_MARGIN_DB in the gain guard below.
            analysis_samples = int(self.PASS1_ANALYSIS_SECONDS * self.sample_rate)
            print(f"(long render: analyzing the first "
                  f"{self.PASS1_ANALYSIS_SECONDS // 60} min)")
        peak_sample = 0.0

        for block, block_start in self._generate_blocks(analysis_samples):
            block = self._apply_fades(block, block_start)
            # LUFS metering runs in pass 1 only - its pass-2 output is never
            # read (F10a)
            self.update_lufs_measurement(block)
            peak_sample = max(peak_sample, float(np.max(np.abs(block))))
            report_progress("Analyzing",
                            int((block_start + len(block)) / analysis_samples * 50))

        # Calculate exact gain needed
        measured_lufs = self.calculate_final_lufs()
        gain_db = self.target_lufs - measured_lufs
        requested_gain_db = gain_db

        # Safety: Limit gain to prevent clipping
        # Calculate maximum safe gain based on measured peak and limiter threshold
        peak_headroom_db = self.peak_limit_dbfs - (20 * np.log10(peak_sample + 1e-12))
        max_safe_gain_db = peak_headroom_db + 3.0  # Allow 3dB into limiter's range
        if analysis_samples < self.total_samples:
            # pass 1 saw only part of the stream: allow for Gaussian-tail
            # peak growth over the unmeasured hours
            max_safe_gain_db -= self.PASS1_TAIL_MARGIN_DB

        if gain_db > max_safe_gain_db:
            print(f"WARNING: Gain limited from {gain_db:.1f}dB to {max_safe_gain_db:.1f}dB to prevent clipping")
            gain_db = max_safe_gain_db

        gain_linear = 10 ** (gain_db / 20)

        # Loudness actually reached, in analyzer-facing terms (what the file
        # will measure), and a note when the guard held it below the target.
        self.achieved_lufs = measured_lufs + gain_db - self.render_lufs_offset
        withheld_db = requested_gain_db - gain_db
        if withheld_db > 0.05:
            self.render_warning = (
                f"rendered at about {self.achieved_lufs:.1f} LUFS, "
                f"{withheld_db:.1f} LU below the {self.target_lufs_analyzer:.1f} "
                "LUFS target (true-peak ceiling)")

        print(f"Pass 1 complete: Measured LUFS: {measured_lufs:.1f}, Applying gain: {gain_db:.1f} dB")

        # ================================================================
        # PASS 2: Generation - Regenerate with exact gain and write to file
        # ================================================================
        print("Pass 2: Generating final audio...")
        # Intentionally the SAME pass number as pass 1: reset_for_pass() derives
        # the RNG seed from it, so this reproduces pass 1's noise bit-for-bit.
        # Do NOT change to reset_for_pass(2) - the gain calculated in pass 1 is
        # only valid if pass 2 generates identical audio.
        self.reset_for_pass(1)

        subtype = 'PCM_24'

        with sf.SoundFile(output_path, 'w', samplerate=self.sample_rate,
                         channels=self.channels, subtype=subtype, format='FLAC') as f:

            # The limiter delays its output by the lookahead; drop that
            # leading silence so the file is exactly total_samples long (the
            # flush below supplies the tail).
            skip = self.lookahead_limiter.get_latency_samples()

            for block, block_start in self._generate_blocks(self.total_samples):
                block = self._apply_fades(block, block_start)
                block = block * gain_linear

                out = self._finalize_chunk(block)
                if skip:
                    drop = min(skip, len(out))
                    out = out[drop:]
                    skip -= drop
                f.write(out)
                report_progress("Generating",
                                50 + int((block_start + len(block)) / self.total_samples * 50))

            # Drain the limiter's lookahead buffer
            flush_samples = self.lookahead_limiter.get_latency_samples()
            if flush_samples > 0:
                silence = np.zeros((flush_samples, self.channels), dtype=np.float32)
                final_tail = self.lookahead_limiter.process(silence)
                f.write(np.clip(final_tail, -1.0, 1.0))

        # Add metadata
        try:
            from mutagen.flac import FLAC
            audio_file = FLAC(output_path)
            audio_file.clear()
            title = (self.preset_id if self.mode == 'preset'
                     else self.match_name if self.mode == 'match'
                     else f'{self.noise_type.capitalize()} Noise')
            audio_file['TITLE'] = title
            audio_file['ALBUM'] = 'Focus & Sleep Sounds'
            audio_file['ARTIST'] = 'AudioEngine'
            audio_file['GENRE'] = 'Ambient'
            comment = (f'Duration: {self.duration_seconds/60:.1f} min, '
                       f'LUFS: {self.achieved_lufs:.1f}, Peak limit: {self.peak_limit_dbfs} dBTP, '
                       f'Type: {self.noise_type}, Mode: {self.mode}, '
                       f'Seed: {self.base_seed}')
            if self.mode == 'preset':
                comment += f', Preset: {self.preset_id}'
            elif self.mode == 'match':
                comment += f', Match: {self.match_name}'
            if self.vary > 0:
                comment += f', Vary: {self.vary:.2f}'
            if self.correction_tag:
                comment += f', Correction: {self.correction_tag}'
            audio_file['COMMENT'] = comment
            audio_file['ENCODER'] = 'AudioEngine v5.0'
            audio_file.save()
            print("Metadata embedded successfully!")
        except ImportError:
            print("Warning: mutagen not installed, metadata not embedded")
        except Exception as e:
            print(f"Warning: Could not embed metadata: {e}")


def render_noise(noise_type='white', duration='1 hour', show_progress=False,
                 stereo_width=None, seed=None, output=None, **engine_kwargs):
    """Build an engine and render one file; returns the filename.

    Raises ValueError for invalid input. The default filename records the
    seed, so renders that differ only by seed never overwrite each other."""

    def progress_callback(stage, percent):
        print(f"[{stage}] {percent}% complete")

    engine = BabyNoiseEngineOptimized(
        noise_type=noise_type,
        duration_str=duration,
        stereo_width=stereo_width,
        seed=seed,
        **engine_kwargs,
    )

    name = engine.preset_id if engine.mode == 'preset' else engine.noise_type
    vary_tag = f"_vary{int(round(engine.vary * 100))}" if engine.vary > 0 else ""
    filename = output or (f"{name}_noise_{duration.replace(' ', '_')}{vary_tag}"
                          f"_seed{engine.base_seed}_optimized.flac")
    engine.generate_and_save_optimized(filename, progress_callback if show_progress else None)
    return filename


def main_optimized(*args, **kwargs):
    """render_noise for callers that want None instead of an exception on
    invalid input (unexpected errors still propagate)."""
    try:
        return render_noise(*args, **kwargs)
    except ValueError as e:
        print(f"Input error: {e}")
        return None
    except MemoryError:
        print("Out of memory!")
        return None


def _build_arg_parser():
    import argparse
    p = argparse.ArgumentParser(
        description='AudioEngine - parametric, analysis-driven noise synthesis')
    # Noise family (aliased to its preset)
    p.add_argument('--noise', choices=['white', 'pink', 'brown'], default=None,
                   help='noise family (alias for its preset; see --list-presets)')
    # Generic options
    p.add_argument('--duration', default='30 mins', help="e.g. '30 mins', '2 hours'")
    p.add_argument('--seed', type=int, default=None, help='PRNG seed for reproducibility')
    p.add_argument('--lufs', type=float, default=None, help='target loudness (LUFS)')
    p.add_argument('-o', '--output', default=None, help='output filename')
    # Stereo control
    p.add_argument('--stereo-width', type=float, default=None,
                   help='legacy stereo width 0..1 (mapped to correlation rho=1-width)')
    p.add_argument('--correlation', type=float, default=None,
                   help='target interchannel correlation rho in [-1, 1]')
    # Parametric mode
    p.add_argument('--slope', type=float, default=None,
                   help='spectral slope dB/octave (+2 to -18); enables parametric mode')
    p.add_argument('--plateau', type=float, default=None,
                   help='low-end plateau corner (Hz)')
    p.add_argument('--lowpass-knee', type=float, default=None,
                   help='high-frequency low-pass knee (Hz)')
    p.add_argument('--lowpass-order', type=int, default=4, help='low-pass order (2-8)')
    p.add_argument('--band-boost', action='append', default=[], metavar='FREQ:GAIN:Q',
                   help='parametric peak/cut, e.g. 432:2.5:1 (repeatable)')
    p.add_argument('--hp', type=float, default=8.0, help='infrasonic high-pass corner (Hz)')
    # Presets and match mode
    p.add_argument('--preset', default=None, help='preset id (see --list-presets)')
    p.add_argument('--vary', type=float, default=None, metavar='AMOUNT',
                   help='seeded spectral variation 0-1 (presets only)')
    p.add_argument('--list-presets', action='store_true', help='list presets and exit')
    p.add_argument('--match', default=None, metavar='ANALYSIS.json',
                   help='reproduce a measured spectrum from an analyzer JSON')
    p.add_argument('--match-index', type=int, default=None,
                   help='index into an analyzer JSON array')
    p.add_argument('--match-file', default=None, metavar='SUBSTRING',
                   help='select array entry by filename substring')
    p.add_argument('--save-preset', default=None, metavar='ID',
                   help='with --match: snapshot the match target as a custom '
                        'band-curve preset (presets_custom.json) and exit')
    p.add_argument('--family', default=None, choices=['white', 'pink', 'brown'],
                   help='with --save-preset: explicit variation family '
                        '(default: the id prefix if it names a family, else '
                        'inferred from the target slope)')
    # Verification
    p.add_argument('--verify', action='store_true',
                   help='closed-loop check: render 300 s, analyze, report vs target, '
                        'apply up to two correction passes if needed')
    return p


def _parse_band_boosts(items):
    boosts = []
    for it in items:
        try:
            f, g, q = it.split(':')
            boosts.append((float(f), float(g), float(q)))
        except ValueError:
            raise ValueError(f"Invalid --band-boost {it!r}; expected FREQ:GAIN:Q")
    return boosts


def main(argv=None):
    """CLI entry point. Returns the process exit code: 0 on success (or a
    passing --verify), 1 when a render or verification fails, 2 for invalid
    arguments."""
    args = _build_arg_parser().parse_args(argv)

    if args.list_presets:
        from presets import PRESETS
        by_family = {}
        for pid in sorted(PRESETS):
            by_family.setdefault(pid.split('_')[0], []).append(pid)
        extras = sorted(set(by_family) - {'white', 'pink', 'brown'})
        for fam in ('white', 'pink', 'brown', *extras):
            if fam not in by_family:
                continue
            print(f"{fam}:")
            for pid in by_family[fam]:
                print(f"  {pid:20s} {PRESETS[pid]['description']}")
        return 0

    engine_kwargs = {}

    if args.save_preset and not args.match:
        print("error: --save-preset requires --match")
        return 2

    if args.vary is not None and (args.match or args.slope is not None):
        print("error: --vary applies to presets only, not --match or --slope")
        return 2

    try:
        if args.match:
            from match import load_match_target
            target = load_match_target(args.match, index=args.match_index,
                                       substring=args.match_file)
            print(f"Match target: {target.name}")
            engine_kwargs['match_target'] = target
            noise_type = args.noise or 'white'
            if args.save_preset:
                from presets import save_custom_preset, preset_entry_from_match
                from envelopes import FAMILY_ENVELOPES
                family = args.family
                if family is None:
                    prefix = args.save_preset.split('_')[0]
                    if prefix in FAMILY_ENVELOPES:
                        family = prefix
                entry = preset_entry_from_match(target, family=family)
                save_custom_preset(args.save_preset, entry)
                print(f"Saved custom preset {args.save_preset!r} (from {target.name}, "
                      f"family {entry['family']}) to presets_custom.json")
                return 0
        elif args.preset:
            engine_kwargs['preset'] = args.preset
            # Keep the noise family consistent with the preset for metadata
            noise_type = args.noise or args.preset.split('_')[0]
        elif args.slope is not None:
            engine_kwargs['spec'] = SpectrumSpec(
                slope_db_per_octave=args.slope,
                plateau_hz=args.plateau,
                lowpass_knee_hz=args.lowpass_knee,
                lowpass_order=args.lowpass_order,
                band_boosts=_parse_band_boosts(args.band_boost),
                hp_hz=args.hp,
            )
            noise_type = args.noise or 'white'
        else:
            noise_type = args.noise or 'pink'

        if args.verify:
            from match import verify_engine_kwargs, AnalyzerNotConfigured
            try:
                report = verify_engine_kwargs(
                    noise_type=noise_type,
                    stereo_width=args.stereo_width, correlation=args.correlation,
                    target_lufs=args.lufs, seed=args.seed, vary=args.vary,
                    **engine_kwargs)
            except AnalyzerNotConfigured as e:
                print(f"error: {e}")
                return 2
            return 0 if report['ok'] else 1

        filename = render_noise(
            noise_type=noise_type,
            duration=args.duration,
            show_progress=True,
            stereo_width=args.stereo_width,
            seed=args.seed,
            target_lufs=args.lufs,
            correlation=args.correlation,
            vary=args.vary,
            output=args.output,
            **engine_kwargs,
        )
    except ValueError as e:
        print(f"Input error: {e}")
        return 2
    except MemoryError:
        print("Out of memory!")
        return 1
    except OSError as e:
        print(f"File error: {e}")
        return 1

    print(f"\nOptimized generation complete! Output: {filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
