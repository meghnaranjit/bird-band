"""
Phase vocoder with peak locking for time stretching and pitch shifting.

Time stretching:
  Uses overlap-add synthesis with per-frame phase propagation.
  Peak locking (Laroche & Dolson 1999) groups each bin to its nearest
  spectral peak and inherits that peak's phase, preserving the phase
  coherence of formants and harmonics. Removes the characteristic
  "phasiness" artifact of naive PV.

Pitch shifting:
  Pitch shift by N semitones = time stretch by 1/ratio + resample by ratio,
  where ratio = 2^(N/12).  Duration is preserved exactly.
"""

import numpy as np
import scipy.signal
from numpy.typing import NDArray


# ─── internal helpers ───────────────────────────────────────────────────────

def _princarg(x: NDArray) -> NDArray:
    """Wrap phase to (-π, π]."""
    return ((x + np.pi) % (2 * np.pi)) - np.pi


def _find_peaks(mag: NDArray, order: int = 2) -> NDArray:
    """
    Local maxima in magnitude spectrum (minimum order=2 bins apart).
    Always includes bin 0 and the Nyquist bin as boundary anchors.
    """
    from scipy.signal import argrelmax
    interior = list(argrelmax(mag, order=order)[0])
    # Boundary anchors so every bin has a region to belong to
    peaks = sorted({0, *interior, len(mag) - 1})
    return np.array(peaks, dtype=np.intp)


def _region_map(n_bins: int, peaks: NDArray) -> NDArray:
    """
    For each bin k, return the index of the nearest peak bin.
    Uses searchsorted for O(n_bins log n_peaks) construction.
    """
    bins = np.arange(n_bins)
    idx = np.searchsorted(peaks, bins)
    idx_l = np.clip(idx - 1, 0, len(peaks) - 1)
    idx_r = np.clip(idx,     0, len(peaks) - 1)
    dist_l = np.abs(bins - peaks[idx_l])
    dist_r = np.abs(bins - peaks[idx_r])
    return peaks[np.where(dist_l <= dist_r, idx_l, idx_r)]  # (n_bins,)


# ─── public API ─────────────────────────────────────────────────────────────

def time_stretch(
    y: NDArray,
    ratio: float,
    n_fft: int = 2048,
    hop: int | None = None,
) -> NDArray:
    """
    Time-stretch *y* by *ratio* using a peak-locking phase vocoder.

    ratio > 1  →  longer output (slower playback, same pitch)
    ratio < 1  →  shorter output (faster playback, same pitch)

    Returns float32 array of length round(len(y) * ratio).
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")

    if hop is None:
        hop = n_fft // 4

    ha   = hop
    hs   = max(1, int(round(ha * ratio)))
    n    = len(y)
    bins = n_fft // 2 + 1

    # Periodic (asymmetric) Hann window — flat top in OLA at 75 % overlap
    win  = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))
    win2 = win ** 2

    # Pad so every sample of *y* falls inside at least one analysis frame
    pad   = n_fft
    y_ext = np.concatenate([np.zeros(pad), y.astype(np.float64), np.zeros(pad)])

    n_frames = max(1, (len(y_ext) - n_fft) // ha + 1)

    omega       = 2.0 * np.pi * np.arange(bins) / n_fft   # expected freq/bin
    phase_accum = np.zeros(bins)
    prev_phase  = np.zeros(bins)

    buf_len = (n_frames + 4) * hs + n_fft
    out_buf  = np.zeros(buf_len)
    win_buf  = np.zeros(buf_len)

    for i in range(n_frames):
        a0 = i * ha
        a1 = a0 + n_fft
        chunk = y_ext[a0:a1] if a1 <= len(y_ext) else \
                np.pad(y_ext[a0:], (0, a1 - len(y_ext)))

        X   = np.fft.rfft(chunk * win)
        mag = np.abs(X)
        ph  = np.angle(X)

        if i == 0:
            # First frame: seed accumulator with actual phase
            phase_accum[:] = ph
        else:
            # ── instantaneous frequency ────────────────────────────────────
            dp         = _princarg(ph - prev_phase - omega * ha)
            true_omega = omega + dp / ha

            # ── peak locking ───────────────────────────────────────────────
            peaks    = _find_peaks(mag)
            rmap     = _region_map(bins, peaks)   # bin → nearest-peak bin
            peak_set = np.zeros(bins, dtype=bool)
            peak_set[peaks] = True

            # 1. Advance peak bins with their own instantaneous frequency
            phase_accum[peak_set] += true_omega[peak_set] * hs

            # 2. Non-peak bins inherit peak phase + analysis-frame offset
            np_mask = ~peak_set
            phase_accum[np_mask] = (
                phase_accum[rmap[np_mask]]
                + (ph[np_mask] - ph[rmap[np_mask]])
            )

        prev_phase[:] = ph

        # ── synthesis frame ────────────────────────────────────────────────
        Y    = mag * np.exp(1j * phase_accum)
        frame = np.real(np.fft.irfft(Y, n_fft)) * win

        s0 = i * hs
        out_buf[s0: s0 + n_fft] += frame
        win_buf[s0: s0 + n_fft] += win2

    # OLA normalisation
    nz = win_buf > 1e-8
    out_buf[nz] /= win_buf[nz]

    # Remove the padded leader (scaled to synthesis domain) and trim
    target = int(round(n * ratio))
    skip   = int(round(pad * ratio))
    result = out_buf[skip: skip + target]
    if len(result) < target:
        result = np.pad(result, (0, target - len(result)))

    return result.astype(np.float32)


def pitch_shift(
    y: NDArray,
    sr: int,
    semitones: float,
    n_fft: int = 2048,
    hop: int | None = None,
) -> NDArray:
    """
    Shift the pitch of *y* by *semitones* (positive = up) while preserving
    duration exactly.

    Algorithm:
      1. Time-stretch by 1/ratio  (changes speed, keeps pitch)
      2. Resample to len(y)       (restores speed, but pitch has shifted)
    where ratio = 2 ** (semitones / 12).
    """
    if semitones == 0:
        return y.copy().astype(np.float32)

    ratio     = 2.0 ** (semitones / 12.0)
    # Stretch by ratio (makes signal ratio× longer at the same pitch),
    # then downsample back to original length — this raises the pitch by ratio.
    stretched = time_stretch(y, ratio, n_fft=n_fft, hop=hop)
    shifted   = scipy.signal.resample(stretched, len(y)).astype(np.float32)
    return shifted
