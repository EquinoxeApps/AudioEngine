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
from datetime import datetime

from spectrum import (SpectrumSpec, SpectralProcessor, curve_from_bands,
                      curve_fingerprint, load_corrections, apply_stored_correction)
from legacy_curves import LEGACY_CURVES

CORRECTIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'corrections.json')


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
    knee_db: float = 2.0  # Soft knee width

    def __post_init__(self):
        self.threshold_linear = 10 ** (self.threshold_db / 20)
        self.lookahead_samples = int(self.lookahead_ms * self.sample_rate / 1000)
        self.attack_coeff = np.exp(-1 / (self.attack_ms * self.sample_rate / 1000))
        self.release_coeff = np.exp(-1 / (self.release_ms * self.sample_rate / 1000))
        # Soft knee of full knee_db width BELOW the threshold, so the ceiling
        # is never exceeded: above knee_end (= threshold) full limiting applies
        self.knee_start = 10 ** ((self.threshold_db - self.knee_db) / 20)
        self.knee_end = self.threshold_linear


class LookaheadLimiter:
    """Professional lookahead limiter with soft knee using vectorized processing"""

    def __init__(self, config: LimiterConfig):
        self.config = config
        # State variables are initialized lazily in process() on first use

    def process(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Process audio chunk with vectorized lookahead limiting"""
        num_samples = len(audio_chunk)

        # Initialize state on first use
        if not hasattr(self, 'lookahead_buffer'):
            self.lookahead_buffer = np.zeros((self.config.lookahead_samples, self.config.channels))

        # Combine lookahead buffer with new audio
        combined = np.vstack([self.lookahead_buffer, audio_chunk])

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
        oversampled = signal.resample_poly(combined_buffer, 4, 1, axis=0)

        # Take the absolute maximum across channels
        abs_signal = np.abs(oversampled).max(axis=1) if oversampled.ndim > 1 else np.abs(oversampled)

        # Sliding window maximum in the oversampled domain; same lookahead
        # duration, so the window is 4x wider in samples.
        # origin parameter shifts the window to be forward-looking (true lookahead)
        # origin=-(L-1)//2 shifts window toward higher indices (future samples)
        L = self.config.lookahead_samples * 4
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
        """Vectorized gain reduction with soft knee"""
        gains = np.ones_like(peaks)

        # Below knee - no reduction
        below_knee = peaks <= self.config.knee_start

        # Above knee - full limiting
        above_knee = peaks >= self.config.knee_end
        gains[above_knee] = self.config.threshold_linear / peaks[above_knee]

        # In knee region - smooth transition
        in_knee = ~below_knee & ~above_knee
        if np.any(in_knee):
            knee_peaks = peaks[in_knee]
            knee_position = (knee_peaks - self.config.knee_start) / (self.config.knee_end - self.config.knee_start)
            knee_factor = knee_position * knee_position
            full_limiting_gain = self.config.threshold_linear / knee_peaks
            gains[in_knee] = 1.0 + (full_limiting_gain - 1.0) * knee_factor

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


# Map legacy (noise_type, audience, profile, brown_variant) configs onto the
# measured pre-refactor curves in legacy_curves.py
def _legacy_curve_key(noise_type, audience, profile, brown_variant):
    if noise_type == 'white':
        return f'white_{audience}_{profile}'
    if noise_type == 'pink':
        return f'pink_{audience}'
    return f'brown_{brown_variant}_{audience}'


class BabyNoiseEngineOptimized:
    """Audio engine for generating parametric / matched / legacy noise.

    Modes (first match wins):
      match_target: reproduce a measured analyzer result (see match.py)
      preset:       named preset from presets.py (SpectrumSpec + LUFS + corr)
      spec:         explicit SpectrumSpec (parametric mode)
      legacy:       noise_type/audience/profile/brown_variant mapped onto the
                    measured pre-refactor curves (default behavior)
    """

    # Class constants
    SUPPORTED_SAMPLE_RATES = [44100, 48000, 88200, 96000, 192000]
    SUPPORTED_BIT_DEPTHS = [16, 24]  # FLAC max is 24-bit
    SUPPORTED_NOISE_TYPES = ['white', 'pink', 'brown']
    MAX_DURATION_HOURS = 12  # Safety limit

    # Optimized chunk size for processing (1 second of audio)
    # This balances memory usage with processing efficiency
    CHUNK_DURATION = 1.0  # seconds

    def __init__(self, noise_type='white', duration_str='1 hour', sample_rate=48000, bit_depth=24,
                 peak_limit_dbfs=-1.0, target_lufs=None, stereo_width=None, seed=None,
                 brown_variant='classic', audience='baby', texture=None, profile='standard',
                 spec=None, preset=None, match_target=None, correlation=None,
                 correlation_bands=None):
        if sample_rate not in self.SUPPORTED_SAMPLE_RATES:
            raise ValueError(f"Unsupported sample rate: {sample_rate}")
        if bit_depth not in self.SUPPORTED_BIT_DEPTHS:
            raise ValueError(f"Unsupported bit depth: {bit_depth}")

        if audience not in ('baby', 'adult'):
            raise ValueError(f"Unsupported audience: {audience}. Must be 'baby' or 'adult'")
        self.audience = audience

        if profile not in ('standard', 'classic', 'tinnitus'):
            raise ValueError(f"Unsupported profile: {profile}. Must be 'standard', 'classic' or 'tinnitus'")
        self.profile = profile if noise_type.lower() == 'white' else 'standard'

        self.noise_type = noise_type.lower()
        self.duration_seconds = self._parse_duration(duration_str)
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth
        self.channels = 2  # Stereo
        self.peak_limit_dbfs = peak_limit_dbfs
        self.brown_variant = brown_variant if noise_type.lower() == 'brown' else None

        # --- Resolve the spectral target and stereo correlation ------------
        # correlation: target interchannel rho in [-1, 1]. The legacy
        # stereo_width scalar maps linearly: width 0 -> rho 1, width 1 -> rho 0.
        self.mode = 'legacy'
        lufs_default = -14.0
        corr = correlation
        corr_bands = correlation_bands

        if match_target is not None:
            self.mode = 'match'
            gain_fn = match_target.curve_fn
            lufs_default = match_target.lufs
            if corr is None:
                corr = match_target.correlation
            if corr_bands is None:
                corr_bands = match_target.correlation_bands
            self.match_name = match_target.name
            texture = texture if texture is not None else 'raw'
        elif preset is not None:
            from presets import PRESETS
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset: {preset}. "
                                 f"Available: {', '.join(sorted(PRESETS))}")
            self.mode = 'preset'
            p = PRESETS[preset]
            self.preset_id = preset
            gain_fn = p['spec'].gain_db
            lufs_default = p['lufs']
            if corr is None:
                corr = p.get('correlation', 0.0)
            if corr_bands is None:
                corr_bands = p.get('correlation_bands')
            texture = texture if texture is not None else p.get('texture', 'raw')
        elif spec is not None:
            self.mode = 'spec'
            gain_fn = spec.gain_db
            if corr is None:
                corr = 0.0
            texture = texture if texture is not None else 'raw'
        else:
            # Legacy mode: reproduce the pre-refactor engine's measured curves
            if self.noise_type not in self.SUPPORTED_NOISE_TYPES:
                raise ValueError(f"Unsupported noise type: {noise_type}")
            key = _legacy_curve_key(self.noise_type, self.audience, self.profile,
                                    self.brown_variant or 'classic')
            entry = LEGACY_CURVES[key]
            self.legacy_key = key
            gain_fn = curve_from_bands(entry['bands'])
            if corr is None and corr_bands is None and stereo_width is None:
                # No explicit stereo control: use the measured legacy correlation
                _, lo, mid, hi = entry['correlation']
                corr_bands = (lo, mid, hi)
            texture = texture if texture is not None else 'smooth'

        # Explicit legacy stereo_width overrides everything (warn-but-work)
        if stereo_width is not None:
            corr = 1.0 - max(0.0, min(1.0, stereo_width))
            corr_bands = None
            print(f"NOTE: stereo_width is legacy; mapped width {stereo_width:.2f} -> "
                  f"correlation rho={corr:.2f} (linear)")

        self.stereo_width = stereo_width  # kept for metadata/compat
        self.correlation = corr if corr is not None else 0.0
        self.correlation_bands = corr_bands

        if texture not in ('raw', 'smooth'):
            raise ValueError(f"Unsupported texture: {texture}. Must be 'raw' or 'smooth'")
        self.texture = texture

        self.target_lufs = target_lufs if target_lufs is not None else lufs_default

        # Apply a stored closed-loop correction for this exact curve, if present
        store = load_corrections(CORRECTIONS_PATH)
        gain_fn, self.curve_fingerprint, had_correction = apply_stored_correction(gain_fn, store)
        if had_correction:
            print(f"Applying stored spectral correction {self.curve_fingerprint}")

        # --- Basic sizing ---------------------------------------------------
        self.total_samples = int(self.duration_seconds * self.sample_rate)
        self.chunk_samples = int(self.CHUNK_DURATION * self.sample_rate)

        # Filter state dict for the remaining IIR stages (LUFS K-weighting,
        # organic spectral drift)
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

        # Initialize random number generator with deterministic seed for reproducibility
        # Uses stable SHA-256 hash instead of Python's str.__hash__() which varies per process
        if seed is not None:
            self.base_seed = int(seed) & 0x7FFFFFFF
        else:
            self.base_seed = stable_seed(f"{noise_type}|{duration_str}|{sample_rate}|{bit_depth}")
        self.rng = np.random.default_rng(self.base_seed)

        # Initialize LUFS measurement state with ring buffer (prevents O(n²) memory growth)
        self._init_lufs_state()

        # Initialize lookahead limiter
        limiter_config = LimiterConfig(
            sample_rate=self.sample_rate,
            channels=self.channels,
            threshold_db=self.peak_limit_dbfs,
            lookahead_ms=5.0,
            attack_ms=0.5,
            release_ms=50.0,
            knee_db=2.0
        )
        self.lookahead_limiter = LookaheadLimiter(limiter_config)
        print(f"Using lookahead limiter with {limiter_config.lookahead_ms}ms lookahead (true-peak, 4x oversampled)")
        print(f"Mode: {self.mode}, target {self.target_lufs:.1f} LUFS, texture: {self.texture}")
        if self.correlation_bands is not None:
            lo, mid, hi = self.correlation_bands
            print(f"Correlation targets: low={lo:.2f} mid={mid:.2f} high={hi:.2f}")
        else:
            print(f"Correlation target: rho={self.correlation:.2f}")

    def _parse_duration(self, duration_str):
        """Parse duration string to seconds with validation"""
        try:
            duration_str = duration_str.lower().strip()
            if 'hour' in duration_str:
                hours = float(duration_str.split()[0])
                if hours <= 0 or hours > self.MAX_DURATION_HOURS:
                    raise ValueError(f"Duration must be between 0 and {self.MAX_DURATION_HOURS} hours")
                return hours * 3600
            elif 'min' in duration_str:
                minutes = float(duration_str.split()[0])
                if minutes <= 0 or minutes > self.MAX_DURATION_HOURS * 60:
                    raise ValueError(f"Duration must be between 0 and {self.MAX_DURATION_HOURS * 60} minutes")
                return minutes * 60
            elif 'sec' in duration_str:
                seconds = float(duration_str.split()[0])
                if seconds <= 0 or seconds > self.MAX_DURATION_HOURS * 3600:
                    raise ValueError(f"Duration must be between 0 and {self.MAX_DURATION_HOURS * 3600} seconds")
                return seconds
            else:
                raise ValueError(f"Invalid duration format: {duration_str}")
        except (IndexError, ValueError) as e:
            raise ValueError(f"Invalid duration format: {duration_str}. {str(e)}")

    def _design_peaking_filter(self, freq, gain_db, Q=0.7):
        """
        Peaking EQ filter (RBJ Audio EQ Cookbook). Used by organic dynamics.
        freq: normalized to Nyquist (0..1)
        gain_db: boost/cut in dB
        Q: bandwidth (higher = narrower)
        """
        A = 10 ** (gain_db / 40.0)
        w0 = np.pi * freq
        cosw0 = np.cos(w0)
        sinw0 = np.sin(w0)
        alpha = sinw0 / (2 * Q)

        b0 = 1 + alpha * A
        b1 = -2 * cosw0
        b2 = 1 - alpha * A
        a0 = 1 + alpha / A
        a1 = -2 * cosw0
        a2 = 1 - alpha / A

        b = np.array([b0/a0, b1/a0, b2/a0], dtype=np.float64)
        a = np.array([1.0, a1/a0, a2/a0], dtype=np.float64)
        return signal.tf2sos(b, a)

    def _init_lufs_state(self):
        """Initialize or reset LUFS measurement state"""
        momentary_window_samples = int(0.4 * self.sample_rate)
        hop_samples = int(0.1 * self.sample_rate)
        lufs_buffer_size = momentary_window_samples * 3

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

    def _generate_noise_chunk(self, chunk_size):
        """Generate a chunk of shaped, correlation-controlled stereo noise.

        Three white sources (shared bed + independent per channel) are drawn
        per chunk, keeping the RNG stream identical regardless of mode; the
        spectral processor handles shaping and stereo blending.
        """
        src = self.rng.standard_normal(size=(chunk_size, 3))
        src *= 0.1  # -20 dB headroom; absolute level is set by LUFS targeting
        out = self.spectral_processor.process(src[:, 0], src[:, 1], src[:, 2])
        return out.astype(np.float32)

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

        # Reset spectral drift state for texture dynamics
        if hasattr(self, '_spectral_drift_state'):
            self._spectral_drift_state = {}
        if hasattr(self, '_drift_sos_cache'):
            del self._drift_sos_cache
        if hasattr(self, '_last_drift_freq'):
            del self._last_drift_freq

        # Reset lookahead limiter
        self.lookahead_limiter.reset()

    def apply_processing_chain_chunk(self, audio_chunk, chunk_idx=0):
        """Apply all post-shaping processing to a single chunk"""
        # Organic dynamics (amplitude breathing, spectral drift, stereo wander)
        audio_chunk = self.apply_organic_dynamics(audio_chunk, chunk_idx)

        # Update LUFS measurement state
        self.update_lufs_measurement(audio_chunk)

        return audio_chunk

    def apply_organic_dynamics(self, audio_chunk, chunk_idx):
        """Apply organic dynamics: slow amplitude breathing, spectral drift, and stereo wander.

        Uses deterministic LFOs seeded from base_seed so dynamics are reproducible
        and consistent across the two-pass processing.

        Amplitude breathing (Layer 1) is adult-only: the infant line is a
        sleep-maintenance loop and must stay steady, since level modulation
        risks micro-arousals. Spectral drift and stereo wander stay at their
        gentle depths for both audiences.
        """
        if self.texture != 'smooth':
            return audio_chunk

        chunk_size = len(audio_chunk)
        # Global sample position for continuous LFO phase
        sample_offset = chunk_idx * self.chunk_samples
        t = (np.arange(chunk_size) + sample_offset) / self.sample_rate  # time in seconds

        output = audio_chunk.copy()

        # ── Layer 1: Amplitude Breathing (adult line only) ──
        # Slow random-ish volume swell, 2-3 dB peak-to-peak
        # Use sum of 3 sine waves at incommensurate frequencies for organic feel
        if self.audience != 'baby':
            breath = (
                0.4 * np.sin(2 * np.pi * t / 8.3)   +  # ~8s period
                0.35 * np.sin(2 * np.pi * t / 12.7)  +  # ~13s period
                0.25 * np.sin(2 * np.pi * t / 21.1)     # ~21s period
            )
            # Scale to ±1.5 dB (total swing ~3 dB)
            breath_db = breath * 1.5
            breath_gain = 10 ** (breath_db / 20.0)
            output = output * breath_gain[:, np.newaxis]

        # ── Layer 2: Spectral Drift ──
        # Slowly modulate a very wide bandpass filter center frequency
        if not hasattr(self, '_spectral_drift_state'):
            self._spectral_drift_state = {}

        drift = (
            0.5 * np.sin(2 * np.pi * t / 15.9) +
            0.3 * np.sin(2 * np.pi * t / 23.3) +
            0.2 * np.sin(2 * np.pi * t / 37.7)
        )

        # Noise-family-specific center frequency and modulation range
        drift_family = self.noise_type if self.noise_type in ('white', 'pink', 'brown') else 'white'
        if drift_family == 'white':
            center_freq = 4000.0
            mod_range = 1500.0
            gain_db = 1.5
        elif drift_family == 'pink':
            center_freq = 1500.0
            mod_range = 500.0
            gain_db = 1.0
        else:  # brown
            center_freq = 300.0
            mod_range = 100.0
            gain_db = 0.8

        # Apply drift as a slow-varying gentle peaking filter
        # One filter per 1s chunk is perceptually smooth given the slow drift periods
        avg_drift = float(np.mean(drift))
        mod_freq = center_freq + avg_drift * mod_range
        mod_freq = max(50.0, min(mod_freq, self.sample_rate / 2 - 1000))
        nyquist = self.sample_rate / 2

        # Only redesign filter when frequency has moved enough to matter
        if not hasattr(self, '_drift_sos_cache') or not hasattr(self, '_last_drift_freq') or abs(mod_freq - self._last_drift_freq) > 5.0:
            self._drift_sos_cache = self._design_peaking_filter(mod_freq / nyquist, gain_db=gain_db, Q=0.3)
            self._last_drift_freq = mod_freq
            # New coefficients invalidate the old filter state - reset to avoid a discontinuity
            self.filter_states.pop('spectral_drift', None)
        drift_sos = self._drift_sos_cache

        if 'spectral_drift' not in self.filter_states:
            self.filter_states['spectral_drift'] = {}
            for ch in range(self.channels):
                self.filter_states['spectral_drift'][ch] = signal.sosfilt_zi(drift_sos) * 0.0

        for ch in range(self.channels):
            output[:, ch], self.filter_states['spectral_drift'][ch] = \
                signal.sosfilt(drift_sos, output[:, ch], zi=self.filter_states['spectral_drift'][ch])

        # ── Layer 3: Stereo Wander ──
        # Slowly drift the L/R balance for spatial movement
        wander = (
            0.5 * np.sin(2 * np.pi * t / 19.1) +
            0.3 * np.sin(2 * np.pi * t / 31.3) +
            0.2 * np.sin(2 * np.pi * t / 11.7)
        )
        # Scale to ±0.8 dB of L/R imbalance (very subtle)
        pan_db = wander * 0.8
        left_gain = 10 ** (pan_db / 20.0)
        right_gain = 10 ** (-pan_db / 20.0)
        output[:, 0] *= left_gain
        output[:, 1] *= right_gain

        return output

    def _finalize_chunk(self, chunk_cpu: np.ndarray, chunk_idx: int) -> np.ndarray:
        """Final stage: true-peak limiting, optional 16-bit dither, clamp."""
        chunk_cpu = np.asarray(chunk_cpu, dtype=np.float32)

        if chunk_cpu.ndim == 1:
            chunk_cpu = chunk_cpu[:, None]
        if chunk_cpu.shape[1] != self.channels:
            chunk_cpu = chunk_cpu[:, :self.channels]

        # True-peak (4x oversampled) limiting AFTER gain normalization
        chunk_cpu = self.lookahead_limiter.process(chunk_cpu)

        # Dither at 16-bit to decorrelate quantization distortion
        if self.bit_depth == 16:
            lsb = 1.0 / (2 ** (self.bit_depth - 1))
            np_rng = np.random.default_rng((self.base_seed + 10_000 + chunk_idx) & 0x7FFFFFFF)
            tpdf = (np_rng.uniform(-0.5, 0.5, size=chunk_cpu.shape) +
                    np_rng.uniform(-0.5, 0.5, size=chunk_cpu.shape)) * lsb
            chunk_cpu = chunk_cpu + tpdf.astype(np.float32)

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

    def _apply_fades(self, chunk: np.ndarray, chunk_idx: int, total_chunks: int) -> np.ndarray:
        """Apply 5-second squared fade-in/out at file boundaries to prevent clicks.

        Applied in BOTH passes so the pass-1 loudness measurement matches the
        final output (matters for short durations)."""
        if chunk_idx == 0:
            fade_samples = min(int(5 * self.sample_rate), len(chunk))
            fade_in = np.linspace(0, 1, fade_samples) ** 2
            chunk[:fade_samples] *= fade_in[:, np.newaxis]

        if chunk_idx == total_chunks - 1:
            fade_samples = min(int(5 * self.sample_rate), len(chunk))
            fade_out = np.linspace(1, 0, fade_samples) ** 2
            chunk[-fade_samples:] *= fade_out[:, np.newaxis]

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

        total_chunks = (self.total_samples + self.chunk_samples - 1) // self.chunk_samples
        peak_sample = 0.0

        for chunk_idx in range(total_chunks):
            chunk_start = chunk_idx * self.chunk_samples
            chunk_end = min(chunk_start + self.chunk_samples, self.total_samples)
            chunk_size = chunk_end - chunk_start

            chunk = self._generate_noise_chunk(chunk_size)
            chunk = self._apply_fades(chunk, chunk_idx, total_chunks)
            chunk = self.apply_processing_chain_chunk(chunk, chunk_idx)

            # Track peak for gain limiting
            chunk_peak = np.max(np.abs(chunk))
            peak_sample = max(peak_sample, chunk_peak)

            report_progress("Analyzing", int((chunk_idx + 1) / total_chunks * 50))

        # Calculate exact gain needed
        measured_lufs = self.calculate_final_lufs()
        gain_db = self.target_lufs - measured_lufs

        # Safety: Limit gain to prevent clipping
        # Calculate maximum safe gain based on measured peak and limiter threshold
        peak_headroom_db = self.peak_limit_dbfs - (20 * np.log10(peak_sample + 1e-12))
        max_safe_gain_db = peak_headroom_db + 3.0  # Allow 3dB into limiter's range

        if gain_db > max_safe_gain_db:
            print(f"WARNING: Gain limited from {gain_db:.1f}dB to {max_safe_gain_db:.1f}dB to prevent clipping")
            gain_db = max_safe_gain_db

        gain_linear = 10 ** (gain_db / 20)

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

        subtype_map = {16: 'PCM_16', 24: 'PCM_24'}
        subtype = subtype_map[self.bit_depth]

        with sf.SoundFile(output_path, 'w', samplerate=self.sample_rate,
                         channels=self.channels, subtype=subtype, format='FLAC') as f:

            for chunk_idx in range(total_chunks):
                chunk_start = chunk_idx * self.chunk_samples
                chunk_end = min(chunk_start + self.chunk_samples, self.total_samples)
                chunk_size = chunk_end - chunk_start

                chunk = self._generate_noise_chunk(chunk_size)
                chunk = self._apply_fades(chunk, chunk_idx, total_chunks)
                chunk = self.apply_processing_chain_chunk(chunk, chunk_idx)
                chunk = chunk * gain_linear

                chunk_cpu = self._finalize_chunk(chunk, chunk_idx)
                f.write(chunk_cpu)
                report_progress("Generating", 50 + int((chunk_idx + 1) / total_chunks * 50))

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
            if self.audience == 'baby':
                audio_file['TITLE'] = f'{self.noise_type.capitalize()} Noise for Babies'
                audio_file['ALBUM'] = 'Sleep Sounds for Infants'
            else:
                audio_file['TITLE'] = f'{self.noise_type.capitalize()} Noise'
                audio_file['ALBUM'] = 'Focus & Sleep Sounds'
            audio_file['ARTIST'] = 'Baby Noise Engine (Optimized)'
            audio_file['DATE'] = str(datetime.now().year)
            audio_file['GENRE'] = 'Ambient'
            audio_file['COMMENT'] = (f'Duration: {self.duration_seconds/60:.1f} min, '
                                     f'LUFS: {self.target_lufs}, Peak limit: {self.peak_limit_dbfs} dBTP, '
                                     f'Type: {self.noise_type}, Audience: {self.audience}, '
                                     f'Texture: {self.texture}, Profile: {self.profile}, '
                                     f'Mode: {self.mode}')
            audio_file['ENCODER'] = 'Baby Noise Engine Optimized v3.0'
            audio_file.save()
            print("Metadata embedded successfully!")
        except ImportError:
            print("Warning: mutagen not installed, metadata not embedded")
        except Exception as e:
            print(f"Warning: Could not embed metadata: {e}")

        print(f"\nTarget LUFS: {self.target_lufs:.1f}")
        print(f"Audio saved: {output_path}")
        report_progress("Complete", 100)


def main_optimized(noise_type='white', duration='1 hour', show_progress=False,
                   stereo_width=None, brown_variant='classic', audience='baby', texture=None,
                   profile='standard', seed=None, output=None, **engine_kwargs):
    """Main function to generate noise using optimized engine"""

    def progress_callback(stage, percent):
        if show_progress:
            print(f"[{stage}] {percent}% complete")

    try:
        engine = BabyNoiseEngineOptimized(
            noise_type=noise_type,
            duration_str=duration,
            stereo_width=stereo_width,
            brown_variant=brown_variant,
            audience=audience,
            texture=texture,
            profile=profile,
            seed=seed,
            **engine_kwargs,
        )

        prefix = 'baby' if audience == 'baby' else 'adult'
        filename = output or f"{prefix}_{noise_type}_noise_{duration.replace(' ', '_')}_optimized.flac"
        engine.generate_and_save_optimized(filename, progress_callback if show_progress else None)

        return filename

    except ValueError as e:
        print(f"Input error: {e}")
        return None
    except MemoryError:
        print(f"Out of memory!")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None


def _build_arg_parser():
    import argparse
    p = argparse.ArgumentParser(
        description='AudioEngine - parametric, analysis-driven noise synthesis')
    # Legacy options (unchanged behavior)
    p.add_argument('--noise', choices=['white', 'pink', 'brown'], default=None,
                   help='legacy noise type (default: pink)')
    p.add_argument('--brown-deep', action='store_true',
                   help='use the deep brown variant (headphones recommended)')
    p.add_argument('--adult', action='store_true', help='adult audience (default: baby)')
    p.add_argument('--raw', action='store_true', help='raw texture (no organic dynamics)')
    p.add_argument('--profile', choices=['standard', 'classic', 'tinnitus'], default='standard',
                   help='sound profile (white noise only)')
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
    p.add_argument('--list-presets', action='store_true', help='list presets and exit')
    p.add_argument('--match', default=None, metavar='ANALYSIS.json',
                   help='reproduce a measured spectrum from an analyzer JSON')
    p.add_argument('--match-index', type=int, default=None,
                   help='index into an analyzer JSON array')
    p.add_argument('--match-file', default=None, metavar='SUBSTRING',
                   help='select array entry by filename substring')
    # Verification
    p.add_argument('--verify', action='store_true',
                   help='closed-loop check: render 300 s, analyze, report vs target, '
                        'apply one correction pass if needed')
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


# Example usage
if __name__ == "__main__":
    args = _build_arg_parser().parse_args()

    if args.list_presets:
        from presets import PRESETS
        for pid, p in sorted(PRESETS.items()):
            print(f"{pid:16s} {p['description']}")
        raise SystemExit(0)

    audience = 'adult' if args.adult else 'baby'
    texture = 'raw' if args.raw else None  # None = mode default
    brown_variant = 'deep' if args.brown_deep else 'classic'

    engine_kwargs = {}

    if args.match:
        from match import load_match_target
        target = load_match_target(args.match, index=args.match_index,
                                   substring=args.match_file)
        print(f"Match target: {target.name}")
        engine_kwargs['match_target'] = target
        noise_type = args.noise or 'white'
    elif args.preset:
        engine_kwargs['preset'] = args.preset
        # Keep the noise family consistent with the preset for metadata/drift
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
        from match import verify_engine_kwargs
        verify_engine_kwargs(noise_type=noise_type, brown_variant=brown_variant,
                             audience=audience, texture=texture, profile=args.profile,
                             stereo_width=args.stereo_width, correlation=args.correlation,
                             target_lufs=args.lufs, **engine_kwargs)
        raise SystemExit(0)

    filename = main_optimized(
        noise_type=noise_type,
        duration=args.duration,
        show_progress=True,
        stereo_width=args.stereo_width,
        brown_variant=brown_variant,
        audience=audience,
        texture=texture,
        profile=args.profile,
        seed=args.seed,
        target_lufs=args.lufs,
        correlation=args.correlation,
        output=args.output,
        **engine_kwargs,
    )
    if filename:
        print(f"\nOptimized generation complete! Output: {filename}")
