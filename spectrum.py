#!/usr/bin/env python3
"""
Parametric spectral core for AudioEngine.

Replaces the per-noise-type IIR filter banks with a single parametric model:

- ``SpectrumSpec`` describes a target magnitude response (broadband slope,
  low-end plateau, high-frequency low-pass knee, parametric band boosts,
  infrasonic high-pass).
- ``curve_from_bands`` builds a gain curve from measured 1/3-octave band
  levels (analyzer JSON) for match mode.
- ``SpectralProcessor`` applies a gain curve to streamed audio via
  overlap-save FFT convolution (exact linear convolution, so chunk seams are
  sample-perfect) and blends a shared noise bed with independent per-channel
  noise to hit a target interchannel correlation, optionally per band.

Everything is pure numpy/scipy and therefore deterministic.
"""

import numpy as np
import scipy.signal as signal
from dataclasses import dataclass, field
import os

# IEC 61260 third-octave band centers, 20 Hz - 20 kHz (matches the analyzer).
THIRD_OCTAVE_CENTERS = [
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
    630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000,
    10000, 12500, 16000, 20000,
]

# Correlation band edges, matching the analyzer's stereo_correlation bands.
CORR_BAND_EDGES = (250.0, 4000.0)  # low < 250 <= mid < 4000 <= high

# Source bands at or below this level are codec/noise floor: treat as a
# ceiling ("at most this level"), never as a target to chase.
FLOOR_DB = -90.0

# Level used for a band reported as silent (-inf dBFS), far below the floor.
SILENT_BAND_DB = -200.0

# Infrasonic high-pass for band-derived curves (curve_from_bands). Below the
# lowest measured band (20 Hz) a flat-extrapolated band curve plus the
# -3 dB/oct PSD tilt would pile inaudible energy into the sub-20 Hz region
# (measured: >50% of total rendered power for deep-brown targets). The curve
# therefore (a) continues its low-end slope below the lowest knot instead of
# going flat, and (b) applies this Butterworth high-pass. The 20 Hz
# third-octave band spans down to ~17.8 Hz: the 18 Hz corner keeps the
# band-integrated 20 Hz loss inside the +-3 dB edge tolerance (~1 dB; the
# closed loop re-learns any residue), while 8th order pulls the 10-17 Hz
# region down fast (brown_depths: 51% -> ~3.5% of total power below 20 Hz).
BAND_CURVE_HP_HZ = 18.0
BAND_CURVE_HP_ORDER = 8

_REFERENCE_HZ = 1000.0  # gain curves are anchored to 0 dB here


# ---------------------------------------------------------------------------
# Parametric spectral model
# ---------------------------------------------------------------------------

@dataclass
class SpectrumSpec:
    """Parametric description of a noise spectrum.

    slope_db_per_octave: broadband PSD slope, +2 to -18 dB/oct (white ~0,
        pink ~-3 to -4.5 per IEC/power convention, brown ~-6 textbook but
        successful content runs -11 to -17).
    plateau_hz: below this frequency the slope flattens to ~0 dB/oct (the
        low-end shelf seen in nearly all competitor files). None = the slope
        continues down to the high-pass.
    lowpass_knee_hz / lowpass_order: high-frequency rolloff knee and
        steepness (Butterworth-equivalent order, 2-8). None = no rolloff.
    band_boosts: list of (freq_hz, gain_db, q) parametric peaks/cuts.
    hp_hz: infrasonic high-pass / DC block corner.
    """
    slope_db_per_octave: float = 0.0
    plateau_hz: float | None = None
    lowpass_knee_hz: float | None = None
    lowpass_order: int = 4
    band_boosts: list = field(default_factory=list)  # list[(freq_hz, gain_db, q)]
    hp_hz: float = 8.0
    hp_order: int = 2

    def __post_init__(self):
        if not (-18.0 <= self.slope_db_per_octave <= 2.0):
            raise ValueError(
                f"slope_db_per_octave must be in [-18, +2], got {self.slope_db_per_octave}")
        if self.plateau_hz is not None and not (5.0 <= self.plateau_hz <= 2000.0):
            raise ValueError(f"plateau_hz out of range: {self.plateau_hz}")
        if self.lowpass_knee_hz is not None:
            if not (np.isfinite(self.lowpass_knee_hz) and self.lowpass_knee_hz > 0):
                raise ValueError(
                    f"lowpass_knee_hz must be a positive frequency, got {self.lowpass_knee_hz}")
            if not (2 <= int(self.lowpass_order) <= 8):
                raise ValueError(f"lowpass_order must be 2-8, got {self.lowpass_order}")
        for boost in self.band_boosts:
            f0, boost_db, q = boost
            if not (np.isfinite(f0) and f0 > 0 and np.isfinite(boost_db)
                    and np.isfinite(q) and q > 0):
                raise ValueError(
                    "band boost needs a positive frequency, a finite gain and "
                    f"a positive Q, got {tuple(boost)}")
        if not (0.0 <= self.hp_hz <= 100.0):
            raise ValueError(f"hp_hz out of range: {self.hp_hz}")

    def _unnanchored_db(self, freqs, sample_rate):
        freqs = np.asarray(freqs, dtype=np.float64)
        f = np.maximum(freqs, 1e-6)

        # Broadband power-law slope, anchored at 1 kHz
        gain = self.slope_db_per_octave * np.log2(f / _REFERENCE_HZ)

        # Low-end plateau: below plateau_hz the response flattens
        if self.plateau_hz is not None:
            plateau_level = self.slope_db_per_octave * np.log2(self.plateau_hz / _REFERENCE_HZ)
            gain = np.where(f < self.plateau_hz, plateau_level, gain)

        # Infrasonic high-pass (Butterworth magnitude, dB)
        if self.hp_hz and self.hp_hz > 0:
            gain = gain - 10.0 * np.log10(1.0 + (self.hp_hz / f) ** (2 * self.hp_order))

        # High-frequency low-pass knee
        if self.lowpass_knee_hz is not None:
            gain = gain - 10.0 * np.log10(
                1.0 + (f / self.lowpass_knee_hz) ** (2 * int(self.lowpass_order)))

        # Parametric band boosts/cuts (exact RBJ peaking-biquad magnitude)
        for boost in self.band_boosts:
            f0, boost_db, q = boost
            gain = gain + peaking_response_db(freqs, f0, boost_db, q, sample_rate)
        return gain

    def gain_db(self, freqs, sample_rate=48000):
        """Magnitude response in dB at the given frequencies (0 dB @ 1 kHz)."""
        gain = self._unnanchored_db(freqs, sample_rate)
        anchor = float(self._unnanchored_db(np.array([_REFERENCE_HZ]), sample_rate)[0])
        return gain - anchor


def peaking_response_db(freqs, f0, gain_db, q, sample_rate=48000):
    """Magnitude response (dB) of an RBJ peaking-EQ biquad at `freqs`."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / sample_rate
    cosw0 = np.cos(w0)
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * A, -2 * cosw0, 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * cosw0, 1 - alpha / A])
    _, h = signal.freqz(b, a, worN=np.asarray(freqs, dtype=np.float64), fs=sample_rate)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


# ---------------------------------------------------------------------------
# Gain curve from measured 1/3-octave bands (match mode)
# ---------------------------------------------------------------------------

def _smooth_log_domain(log_f, vals_db, width_bins=5):
    """Light moving-average smoothing in the log-frequency domain."""
    if width_bins <= 1 or len(vals_db) < width_bins:
        return vals_db
    kernel = np.hanning(width_bins)
    kernel /= kernel.sum()
    padded = np.pad(vals_db, width_bins // 2, mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def cap_ceiling_fn(knot_hz, knot_levels_db, cap_mask):
    """Ceiling callable for floored (codec/noise-floor) bands.

    knot_hz / knot_levels_db: ALL knots of the curve (ascending), caps and
    anchors alike; cap_mask marks the floored ones. Returns
    fn(freqs) -> ceiling dB, +inf where unconstrained.

    A cap constrains only where the source is actually floored: each maximal
    run of consecutive caps gets a ceiling that leads in from the knot just
    before the run and back out to the knot just after it. There is NO flat
    extrapolation past the outermost cap of a run, and no interpolation
    across above-floor knots between runs - so spectra that recover above
    the floor at higher frequencies are never clamped by a cap.
    """
    x = np.log10(np.asarray(knot_hz, dtype=np.float64))
    y = np.asarray(knot_levels_db, dtype=np.float64)
    caps = np.asarray(cap_mask, dtype=bool)
    order = np.argsort(x)
    x, y, caps = x[order], y[order], caps[order]

    segments = []  # (xs, ys) per contiguous cap run, incl. lead-in/out knots
    i = 0
    n = len(x)
    while i < n:
        if not caps[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and caps[j + 1]:
            j += 1
        lo = i - 1 if i > 0 else i          # lead-in knot (the run itself if none)
        hi = j + 1 if j + 1 < n else j      # lead-out knot
        segments.append((x[lo:hi + 1], y[lo:hi + 1]))
        i = j + 1

    def ceiling(freqs):
        xx = np.log10(np.maximum(np.asarray(freqs, dtype=np.float64), 1e-6))
        out = np.full(xx.shape, np.inf)
        for xs, ys in segments:
            m = (xx >= xs[0]) & (xx <= xs[-1])
            if m.any():
                out[m] = np.minimum(out[m], np.interp(xx[m], xs, ys))
        return out

    return ceiling


def curve_from_bands(bands, floor_db=FLOOR_DB, anchor_hz=_REFERENCE_HZ,
                     hp_hz=BAND_CURVE_HP_HZ, hp_order=BAND_CURVE_HP_ORDER):
    """Build a gain-curve callable from measured 1/3-octave band levels.

    bands: list of dicts ({"center_hz", "level_dbfs"}) or (center, level) pairs.
    Bands at or below `floor_db` are treated as ceilings, not targets.
    Band-integrated levels are converted to a PSD-domain response (-3 dB/oct
    bandwidth tilt removed), so a render through this curve reproduces the
    source's measured band levels. Returns fn(freqs) -> dB, 0 dB @ anchor_hz.

    hp_hz / hp_order: infrasonic high-pass applied to the PSD response
    (Butterworth magnitude), same treatment SpectrumSpec curves get via
    SpectrumSpec.hp_hz. Below the lowest measured band the flat-extrapolated
    band curve plus the -3 dB/oct tilt would otherwise pile energy into the
    sub-20 Hz region. hp_hz=0 disables.
    """
    pts = []
    for b in bands:
        if isinstance(b, dict):
            pts.append((float(b["center_hz"]), float(b["level_dbfs"])))
        else:
            pts.append((float(b[0]), float(b[1])))
    for c, l in pts:
        if not (np.isfinite(c) and c > 0):
            raise ValueError(f"Band center must be a positive frequency, got {c}")
        if np.isnan(l) or l == np.inf:
            raise ValueError(f"Band level at {c:g} Hz is not a number: {l}")
    # A silent band (-inf dBFS) is a floor band like any other; keep it finite
    # so it cannot poison the interpolation of its neighbours.
    pts = [(c, l if l != -np.inf else SILENT_BAND_DB) for c, l in pts]
    pts.sort()

    anchors = [(c, l) for c, l in pts if l > floor_db]
    caps = [(c, l) for c, l in pts if l <= floor_db]
    if len(anchors) < 2:
        raise ValueError("Fewer than 2 bands above the noise floor; cannot build a curve")

    a_f = np.log10([c for c, _ in anchors])
    a_l = np.array([l for _, l in anchors])

    # Combined knot list: anchors keep their levels; floored bands act only as
    # ceilings at their own frequency (knot level = min(cap, anchor shape)).
    knots = {c: l for c, l in anchors}
    cap_knots = {}
    for c, l in caps:
        cap_knots[c] = min(l, float(np.interp(np.log10(c), a_f, a_l)))
        knots[c] = cap_knots[c]
    k_c = sorted(knots)
    k_f = np.log10(k_c)
    k_l = np.array([knots[c] for c in k_c])

    # Resample onto a fixed internal log grid so smoothing is grid-independent
    # (~1/12-octave window), then evaluate by interpolation from that grid.
    grid_x = np.linspace(np.log10(5.0), np.log10(24000.0), 1200)
    grid_y = np.interp(grid_x, k_f, k_l)
    # Low-end continuation: below the lowest knot, extend the local low-end
    # slope of the measured bands (clamped to >= 0 dB/decade so the curve can
    # never rise toward DC) instead of flat extrapolation - a flat shelf here
    # becomes rising infrasonic PSD once the -3 dB/oct tilt is removed below.
    lo_slope = max((a_l[1] - a_l[0]) / (a_f[1] - a_f[0]), 0.0)
    below = grid_x < k_f[0]
    grid_y[below] = k_l[0] + lo_slope * (grid_x[below] - k_f[0])
    grid_y = _smooth_log_domain(grid_x, grid_y,
                                width_bins=max(3, int(1200 / (np.log10(24000 / 5.0) * 12))))
    if cap_knots:
        # Re-enforce the ceilings after smoothing (smoothing can overshoot).
        # Each contiguous run of caps constrains only its own region (lead-in
        # from the knot before the run, lead-out to the knot after it) - a
        # cap must never clamp above-floor bands, e.g. an HF region that
        # recovers above the floor past the last capped band. Ceiling knots
        # sit 1 dB below the cap so grid interpolation at the corner stays
        # under it.
        is_cap = [c in cap_knots for c in k_c]
        ceil_levels = [l - 1.0 if cap else l for l, cap in zip(k_l, is_cap)]
        grid_y = np.minimum(grid_y,
                            cap_ceiling_fn(k_c, ceil_levels, is_cap)(10.0 ** grid_x))
    # Convert band-integrated levels to a PSD (per-Hz) response: third-octave
    # band power = PSD + 10*log10(bandwidth), and bandwidth ~ f, so the filter
    # response must be the band curve minus 10*log10(f) (a -3 dB/oct tilt).
    grid_y = grid_y - 10.0 * (grid_x - np.log10(anchor_hz))

    # Infrasonic high-pass (see BAND_CURVE_HP_HZ): keeps the flat-extrapolated
    # low end from translating into rising infrasonic PSD.
    if hp_hz and hp_hz > 0:
        grid_y = grid_y - 10.0 * np.log10(
            1.0 + (hp_hz / (10.0 ** grid_x)) ** (2 * int(hp_order)))

    def fn(freqs):
        freqs = np.asarray(freqs, dtype=np.float64)
        x = np.log10(np.maximum(freqs, 1e-6))
        curve = np.interp(x, grid_x, grid_y)
        anchor = np.interp(np.log10(anchor_hz), grid_x, grid_y)
        return curve - anchor

    return fn


def correction_curve(centers_hz, deltas_db):
    """Build an additive correction curve from per-band error deltas.

    The correction is the negative of the measured error, interpolated in
    log-f (flat above the highest band, tapered to zero below the lowest -
    there is no measurement to correct against down there), lightly smoothed.
    Feed the returned callable into `combine_curves`.
    """
    x = np.log10(np.asarray(centers_hz, dtype=np.float64))
    corr = -np.asarray(deltas_db, dtype=np.float64)

    # Fixed internal log grid keeps smoothing independent of the caller's grid
    grid_x = np.linspace(np.log10(5.0), np.log10(24000.0), 1200)
    grid_y = np.interp(grid_x, x, corr)
    # No measurement exists below the analyzer's lowest band: when the
    # correction reaches down to it, taper to zero over the third-octave
    # below instead of flat-extrapolating, so a correction cannot re-inflate
    # the infrasonic region that curve_from_bands' high-pass removes.
    c0 = x[0]
    if c0 <= np.log10(20.0) + 1e-9:
        ramp_lo = c0 - np.log10(2.0 ** (1.0 / 3.0))
        below = grid_x < c0
        grid_y[below] = grid_y[below] * np.clip(
            (grid_x[below] - ramp_lo) / (c0 - ramp_lo), 0.0, 1.0)
    grid_y = _smooth_log_domain(grid_x, grid_y,
                                width_bins=max(3, int(1200 / (np.log10(24000 / 5.0) * 24))))

    def fn(freqs):
        freqs = np.asarray(freqs, dtype=np.float64)
        xi = np.log10(np.maximum(freqs, 1e-6))
        return np.interp(xi, grid_x, grid_y)

    return fn


def combine_curves(*fns):
    """Sum several gain-curve callables into one."""
    def combined(freqs):
        total = 0.0
        for fn in fns:
            total = total + fn(freqs)
        return total
    return combined


# ---------------------------------------------------------------------------
# Correction store: per-curve spectral corrections learned by the retired
# closed-loop verification. Read-only now - renders apply them, nothing
# writes them.
# ---------------------------------------------------------------------------

def curve_fingerprint(gain_db_fn, extra=""):
    """Stable hash of a gain curve sampled at the 31 third-octave centers."""
    import hashlib
    vals = gain_db_fn(np.array(THIRD_OCTAVE_CENTERS, dtype=np.float64))
    s = '|'.join(f'{v:.2f}' for v in vals) + '|' + str(extra)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]


def load_corrections(path):
    """Load the correction store ({fingerprint: {centers, deltas}})."""
    import json
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def apply_stored_correction(gain_db_fn, store):
    """Wrap `gain_db_fn` with its stored correction curve, if any."""
    fp = curve_fingerprint(gain_db_fn)
    entry = store.get(fp)
    if entry is None:
        return gain_db_fn, fp, False
    corr = correction_curve(entry['centers'], entry['deltas'])
    return combine_curves(gain_db_fn, corr), fp, True


# ---------------------------------------------------------------------------
# Analyzer mirror: correlation bandpass power responses
# ---------------------------------------------------------------------------

# The analyzer's stereo_correlation bands: (20-250, 250-4000, 4000-0.95*nyq).
ANALYZER_CORR_BAND_LO_HZ = 20.0

# A per-band correlation target whose predicted analyzer reading is further
# off than this after calibration is reported as unreachable.
CALIBRATION_WARN_TOL = 0.05


def analyzer_corr_band_weights(freqs, sample_rate):
    """Power responses |H(f)|^4 of the analyzer's correlation bandpasses.

    The analyzer filters each channel with 4th-order Butterworth bandpasses
    via sosfiltfilt (forward+backward), so the energy weighting is |H|^4,
    not |H|^2. Shared by the shaper's correlation calibration and by
    variation.derived_broadband_corr - do not duplicate the edges/design.
    """
    nyq = sample_rate / 2.0
    lo_e, hi_e = CORR_BAND_EDGES
    weights = []
    for lo, hi in ((ANALYZER_CORR_BAND_LO_HZ, lo_e), (lo_e, hi_e),
                   (hi_e, nyq * 0.95)):
        b, a = signal.butter(4, [lo, min(hi, nyq * 0.99)], btype='band',
                             output='ba', fs=sample_rate)
        _, h = signal.freqz(b, a, worN=freqs, fs=sample_rate)
        weights.append(np.abs(h) ** 4)
    return weights


# ---------------------------------------------------------------------------
# Streaming spectral shaper with correlation-controlled stereo blending
# ---------------------------------------------------------------------------

def _kaiser(M, beta=14.0):
    return signal.windows.kaiser(M, beta, sym=True)


class SpectralProcessor:
    """Streamed overlap-save FFT shaper + stereo correlation blender.

    Three noise sources are processed per chunk: a shared bed (common) and
    one independent stream per output channel. The per-band targets are
    cross-faded into one correlation profile rho(f); every frequency then
    mixes sqrt(|rho(f)|) of the bed with sqrt(1-|rho(f)|) of the independent
    stream (sign flips on the right channel where rho(f) < 0). The two
    weights are power-complementary at every frequency, so each channel's
    spectrum is exactly the target curve whatever the correlation targets.

    Filtering is exact linear convolution carried across chunks via
    overlap-save, so output is sample-identical to processing the whole
    stream in one pass (no clicks at chunk seams).
    """

    def __init__(self, sample_rate, gain_db_fn, correlation=0.0,
                 correlation_bands=None, fir_len=32768):
        """correlation: broadband target rho in [-1, 1].
        correlation_bands: optional (low, mid, high) tuple overriding
            `correlation` per band (edges at 250 Hz / 4 kHz, like the analyzer).
        fir_len: FIR length; sets the low-frequency resolution (fs/fir_len Hz).
        """
        self.sample_rate = int(sample_rate)
        self.fir_len = int(fir_len)
        self.gain_db_fn = gain_db_fn

        if correlation_bands is not None:
            rhos = [float(r) for r in correlation_bands]
            self._per_band = True
        else:
            rhos = [float(correlation)] * 3
            self._per_band = False
        for r in rhos:
            if not (-1.0 <= r <= 1.0):
                raise ValueError(f"correlation must be in [-1, 1], got {r}")
        self.rhos = rhos

        self._design_filters()
        self._calibrate_rhos()
        self.reset()

    # -- correlation calibration --------------------------------------------
    #
    # The analyzer measures band correlations through 4th-order Butterworth
    # bandpasses whose skirts leak neighboring bands' correlation into each
    # measurement. We predict exactly what the analyzer will report (inner
    # products of the bandpassed FIRs, exact for white inputs) and nudge the
    # per-band blend rhos until the prediction matches the targets.

    def _analyzer_band_weights(self, freqs):
        """Analyzer bandpass power responses |H(f)|^4 at the given frequencies."""
        return analyzer_corr_band_weights(freqs, self.sample_rate)

    def _predicted_correlations(self):
        """Predicted (broadband, low, mid, high) correlations of the output.

        Computed in the frequency domain: for white inputs, the analyzer's
        bandpassed covariance is sum(W * Hcl * conj(Hcr)) etc., with W the
        analyzer bandpass power response. Exact, and free of the time-domain
        filter's dynamic-range leakage artifacts.
        """
        n_fft = 4 * self.fir_len
        freqs = np.fft.rfftfreq(n_fft, 1.0 / self.sample_rate)
        Hcl = np.fft.rfft(self._fir_common_l, n_fft)
        Hcr = np.fft.rfft(self._fir_common_r if self._fir_common_r is not None
                          else self._fir_common_l, n_fft)
        Hi = np.fft.rfft(self._fir_ind, n_fft) if self._fir_ind is not None \
            else np.zeros_like(Hcl)
        ind_pow = np.abs(Hi) ** 2

        def corr_of(w):
            cov = np.real(np.sum(w * Hcl * np.conj(Hcr)))
            vl = np.sum(w * (np.abs(Hcl) ** 2 + ind_pow))
            vr = np.sum(w * (np.abs(Hcr) ** 2 + ind_pow))
            if vl <= 0 or vr <= 0:
                return 1.0
            return float(cov / np.sqrt(vl * vr))

        preds = [corr_of(np.ones_like(freqs))]
        for w in self._analyzer_band_weights(freqs):
            preds.append(corr_of(w))
        return preds  # broadband, low, mid, high

    def _calibrate_rhos(self, max_iter=8, tol=0.01):
        targets = [self.rhos[0]] * 3 if not self._per_band else list(self.rhos)
        rhos = list(targets)
        for _ in range(max_iter):
            self.rhos = rhos
            self._design_filters()
            preds = self._predicted_correlations()[1:]  # per-band
            errs = [t - p for t, p in zip(targets, preds)]
            if all(abs(e) < tol for e in errs):
                break
            new_rhos = [np.clip(r + 1.2 * e, -1.0, 1.0) for r, e in zip(rhos, errs)]
            if all(abs(n - r) < 1e-9 for n, r in zip(new_rhos, rhos)):
                break  # saturated
            rhos = new_rhos
        self.rhos = rhos
        self._design_filters()

        # What the analyzer is predicted to read, and how far that is from
        # the request. A target can be unreachable: on a steep spectrum the
        # energy leaking through a bandpass skirt from the neighboring band
        # dominates the measurement, and the blend saturates at +-1.
        self.target_rhos = targets
        self.predicted_correlations = self._predicted_correlations()
        errs = [abs(t - p) for t, p in
                zip(targets, self.predicted_correlations[1:])]
        self.calibration_error = max(errs)
        if self.calibration_error > CALIBRATION_WARN_TOL:
            for name, t, p, e in zip(('low', 'mid', 'high'), targets,
                                     self.predicted_correlations[1:], errs):
                if e > CALIBRATION_WARN_TOL:
                    print(f"WARNING: {name}-band correlation target {t:+.2f} is "
                          f"unreachable for this spectrum; predicted {p:+.2f}")

    # -- filter design -----------------------------------------------------

    def _band_masks(self, freqs):
        """Butterworth-power crossover masks (low, mid, high); columns sum to 1.

        4th-order Butterworth power responses at the analyzer's band edges,
        so the blend transitions live inside the same skirts the analyzer
        measures through.
        """
        f = np.asarray(freqs, dtype=np.float64)
        lo_e, hi_e = CORR_BAND_EDGES
        low = 1.0 / (1.0 + (f / lo_e) ** 8)
        high = 1.0 / (1.0 + (hi_e / np.maximum(f, 1e-9)) ** 8)
        mid = np.maximum(1.0 - low - high, 0.0)
        total = low + mid + high
        return low / total, mid / total, high / total

    def _design_filters(self):
        M = self.fir_len
        freqs = np.fft.rfftfreq(M, 1.0 / self.sample_rate)
        # Evaluate the gain curve; bin 0 is DC (avoid log(0) in callables)
        g = self.gain_db_fn(np.maximum(freqs, 1e-6))
        H = 10.0 ** (g / 20.0)
        H[0] = 0.0  # hard DC block
        if not np.all(np.isfinite(H)):
            raise ValueError("The gain curve is not finite at every frequency; "
                             "check the spectrum parameters or band levels")

        # Cross-fade the per-band targets into one correlation profile, then
        # derive both source weights from it. Cross-fading the weights
        # themselves is not power-preserving: where adjacent bands differ the
        # channel spectrum notches at the crossover (-3 dB for rho 0 -> -1).
        rho_f = np.zeros_like(H)
        for rho, mask in zip(self.rhos, self._band_masks(freqs)):
            rho_f += mask * rho
        rho_f = np.clip(rho_f, -1.0, 1.0)
        c = np.sqrt(np.abs(rho_f))
        s = np.sqrt(1.0 - np.abs(rho_f))

        # Zero-phase responses per source/ear pair
        resp_common_l = c * H
        resp_common_r = np.where(rho_f < 0, -1.0, 1.0) * c * H
        resp_ind = s * H

        window = _kaiser(M)
        self._mono = bool(np.allclose(resp_common_l, resp_common_r) and
                          np.allclose(resp_ind, 0.0))

        def to_fir(resp):
            h = np.fft.irfft(resp, n=M)
            h = np.roll(h, M // 2) * window  # causal, linear phase
            return h

        self._fir_common_l = to_fir(resp_common_l)
        self._fir_ind = None if np.allclose(resp_ind, 0.0) else to_fir(resp_ind)
        self._fir_common_r = None if self._mono else to_fir(resp_common_r)

        self._fft_cache = {}  # N -> dict of filter FFTs

    def _filter_ffts(self, n_fft):
        if n_fft not in self._fft_cache:
            entry = {
                'common_l': np.fft.rfft(self._fir_common_l, n_fft),
                'common_r': None if self._fir_common_r is None
                else np.fft.rfft(self._fir_common_r, n_fft),
                'ind': None if self._fir_ind is None
                else np.fft.rfft(self._fir_ind, n_fft),
            }
            self._fft_cache[n_fft] = entry
        return self._fft_cache[n_fft]

    # -- streaming ---------------------------------------------------------

    def reset(self):
        """Clear overlap tails (call between passes)."""
        self._tails = None

    def process(self, common, ind_l, ind_r):
        """Process one chunk of the three sources; returns (n, 2) float64."""
        n = len(common)
        M = self.fir_len
        if self._tails is None:
            self._tails = {
                'common': np.zeros(M - 1),
                'ind_l': np.zeros(M - 1),
                'ind_r': np.zeros(M - 1),
            }

        x_common = np.concatenate([self._tails['common'], common])
        self._tails['common'] = x_common[-(M - 1):]

        n_fft = 1 << (M - 1 + n - 1).bit_length()
        ffts = self._filter_ffts(n_fft)

        Xc = np.fft.rfft(x_common, n_fft)
        spec_l = Xc * ffts['common_l']
        spec_r = spec_l if self._mono else Xc * ffts['common_r']

        if ffts['ind'] is not None:
            x_il = np.concatenate([self._tails['ind_l'], ind_l])
            x_ir = np.concatenate([self._tails['ind_r'], ind_r])
            self._tails['ind_l'] = x_il[-(M - 1):]
            self._tails['ind_r'] = x_ir[-(M - 1):]
            ind = ffts['ind']
            spec_l = spec_l + np.fft.rfft(x_il, n_fft) * ind
            spec_r = spec_r + np.fft.rfft(x_ir, n_fft) * ind

        out_l = np.fft.irfft(spec_l, n_fft)[M - 1:M - 1 + n]
        out_r = out_l if self._mono else np.fft.irfft(spec_r, n_fft)[M - 1:M - 1 + n]

        return np.stack([out_l, out_r], axis=1)
