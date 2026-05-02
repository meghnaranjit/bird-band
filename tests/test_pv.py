"""
Unit tests for the phase-vocoder pitch shifter / time stretcher (src/pv.py).

Chirp signals are ideal test inputs because:
- They sweep through a range of frequencies, exercising the PV's
  instantaneous-frequency tracking across the spectrum.
- A pitch-shifted chirp has analytically known start/end frequencies,
  making correctness easy to verify.
- Time-stretching a chirp should slow the sweep without changing the
  frequency range, which is also verifiable.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.signal

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from pv import time_stretch, pitch_shift


SR = 22050
DUR = 1.0  # seconds — long enough for clean STFT analysis


# ─── helpers ────────────────────────────────────────────────────────────────

def make_chirp(f0: float, f1: float, dur: float = DUR,
               sr: int = SR) -> np.ndarray:
    """Linear chirp from f0 to f1 Hz, amplitude 0.8."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return 0.8 * scipy.signal.chirp(t, f0, dur, f1, method="linear").astype(np.float32)


def make_sine(freq: float, dur: float = DUR, sr: int = SR) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return 0.8 * np.sin(2 * np.pi * freq * t).astype(np.float32)


def dominant_freq(signal: np.ndarray, sr: int = SR,
                  n_fft: int = 4096, frame: int = 5) -> float:
    """Dominant frequency (Hz) at a given STFT frame index."""
    stft = np.abs(np.fft.rfft(
        signal[frame * (n_fft // 4): frame * (n_fft // 4) + n_fft]
        * np.hanning(n_fft)
    ))
    return float(np.argmax(stft) * sr / n_fft)


def chirp_freq_at(t_frac: float, f0: float, f1: float,
                  dur: float = DUR) -> float:
    """Instantaneous frequency of a linear chirp at fractional time t_frac."""
    return f0 + (f1 - f0) * t_frac


# ─── time_stretch tests ─────────────────────────────────────────────────────

class TestTimeStretch:

    def test_output_length_ratios(self):
        """Output length is round(len(y) * ratio) for a range of ratios."""
        y = make_chirp(200, 800)
        for ratio in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            out = time_stretch(y, ratio)
            expected = round(len(y) * ratio)
            assert abs(len(out) - expected) <= 4, \
                f"ratio={ratio}: expected {expected}, got {len(out)}"

    def test_unity_ratio_is_near_identical(self):
        """ratio=1.0 should produce a signal very close to the input."""
        y = make_chirp(300, 600)
        out = time_stretch(y, 1.0)
        assert len(out) == len(y)
        # Allow some amplitude difference but the waveform shape must match
        corr = float(np.corrcoef(y, out)[0, 1])
        assert corr > 0.90, f"Unity stretch correlation too low: {corr:.3f}"

    def test_preserves_pitch_on_sine(self):
        """Stretching a pure tone should not change its frequency."""
        freq = 440.0
        y = make_sine(freq)
        out = time_stretch(y, 1.5)
        # Measure freq in the *middle* of the stretched signal
        mid = len(out) // 2
        n_fft = 4096
        frame = out[mid: mid + n_fft] * np.hanning(n_fft)
        spectrum = np.abs(np.fft.rfft(frame))
        f_out = float(np.argmax(spectrum) * SR / n_fft)
        assert abs(f_out - freq) / freq < 0.05, \
            f"Stretch changed pitch: expected {freq}Hz, got {f_out:.1f}Hz"

    def test_stretch_slows_chirp_sweep(self):
        """
        Stretching a chirp by 2× should halve the rate of frequency change.
        At t=0.5 in the output (which corresponds to t=0.25 in the input),
        the instantaneous frequency should match the chirp's value at t=0.25.
        """
        f0, f1 = 200.0, 1000.0
        y   = make_chirp(f0, f1)
        out = time_stretch(y, 2.0)

        n_fft = 4096
        # Fractional position is preserved by PV: 25 % into the output
        # corresponds to 25 % into the input (in sample-fraction terms).
        # In absolute time: 25 % of 2 s = 0.5 s = original position 0.5 / 2 = 0.25 s.
        pos   = int(0.25 * len(out))
        t_in  = 0.25
        f_expected = chirp_freq_at(t_in, f0, f1)

        frame    = out[pos: pos + n_fft] * np.hanning(n_fft)
        spectrum = np.abs(np.fft.rfft(frame))
        f_out    = float(np.argmax(spectrum) * SR / n_fft)

        tol = 0.20 * f_expected
        assert abs(f_out - f_expected) < tol, \
            f"Stretched chirp: expected ~{f_expected:.0f}Hz at t=0.25, got {f_out:.0f}Hz"


# ─── pitch_shift tests ──────────────────────────────────────────────────────

class TestPitchShift:

    def test_duration_preserved(self):
        """Output must be exactly the same length as input."""
        y = make_chirp(300, 600)
        for semitones in (-12, -7, -3, 0, 3, 7, 12):
            out = pitch_shift(y, SR, semitones)
            assert len(out) == len(y), \
                f"semitones={semitones}: length {len(out)} ≠ {len(y)}"

    def test_zero_shift_is_identical(self):
        y   = make_chirp(300, 600)
        out = pitch_shift(y, SR, 0)
        np.testing.assert_array_equal(out, y)

    def test_octave_up_sine(self):
        """Shifting a 440 Hz sine up by 12 semitones → 880 Hz."""
        y   = make_sine(440.0)
        out = pitch_shift(y, SR, 12)

        n_fft = 4096
        mid = len(out) // 2
        frame = out[mid: mid + n_fft] * np.hanning(n_fft)
        f_out = float(np.argmax(np.abs(np.fft.rfft(frame))) * SR / n_fft)

        assert abs(f_out - 880.0) / 880.0 < 0.06, \
            f"+12 semitones: expected ~880Hz, got {f_out:.1f}Hz"

    def test_octave_down_sine(self):
        """Shifting a 880 Hz sine down by 12 semitones → 440 Hz."""
        y   = make_sine(880.0)
        out = pitch_shift(y, SR, -12)

        n_fft = 4096
        mid = len(out) // 2
        frame = out[mid: mid + n_fft] * np.hanning(n_fft)
        f_out = float(np.argmax(np.abs(np.fft.rfft(frame))) * SR / n_fft)

        assert abs(f_out - 440.0) / 440.0 < 0.06, \
            f"-12 semitones: expected ~440Hz, got {f_out:.1f}Hz"

    def test_pitch_shift_chirp_start_frequency(self):
        """
        Chirp 440→880 Hz shifted up 12 semitones.
        Near the start of the output the dominant frequency should be ~880 Hz.
        """
        f0, f1 = 440.0, 880.0
        y   = make_chirp(f0, f1)
        out = pitch_shift(y, SR, 12)

        n_fft = 4096
        # Use a frame well into the signal to avoid edge transients
        start_pos = int(0.05 * len(out))
        frame = out[start_pos: start_pos + n_fft] * np.hanning(n_fft)
        f_out = float(np.argmax(np.abs(np.fft.rfft(frame))) * SR / n_fft)

        expected = f0 * 2.0   # 880 Hz
        tol = 0.20 * expected
        assert abs(f_out - expected) < tol, \
            f"Chirp start: expected ~{expected:.0f}Hz, got {f_out:.0f}Hz"

    def test_pitch_shift_chirp_end_frequency(self):
        """
        Chirp 440→880 Hz shifted up 12 semitones.
        Near the end of the output the dominant frequency should be ~1760 Hz.
        """
        f0, f1 = 440.0, 880.0
        y   = make_chirp(f0, f1)
        out = pitch_shift(y, SR, 12)

        n_fft = 4096
        # Frame near the end, leave a guard for edge effects
        end_pos = len(out) - int(0.10 * len(out)) - n_fft
        end_pos = max(0, end_pos)
        frame   = out[end_pos: end_pos + n_fft] * np.hanning(n_fft)
        f_out   = float(np.argmax(np.abs(np.fft.rfft(frame))) * SR / n_fft)

        expected = f1 * 2.0   # 1760 Hz
        tol = 0.20 * expected
        assert abs(f_out - expected) < tol, \
            f"Chirp end: expected ~{expected:.0f}Hz, got {f_out:.0f}Hz"

    def test_pitch_shift_chirp_sweep_direction(self):
        """
        Regardless of shift amount, a rising chirp should remain rising.
        The frequency at the end of the output must be higher than at the start.
        """
        y   = make_chirp(300.0, 900.0)
        n_fft = 4096

        for semitones in (-5, 0, 5, 12):
            out = pitch_shift(y, SR, semitones)

            early = out[int(0.05 * len(out)): int(0.05 * len(out)) + n_fft]
            late  = out[len(out) - n_fft - int(0.05 * len(out)):
                        len(out) - int(0.05 * len(out))]

            early = early * np.hanning(len(early))
            late  = late  * np.hanning(len(late))

            f_early = float(np.argmax(np.abs(np.fft.rfft(early, n_fft))) * SR / n_fft)
            f_late  = float(np.argmax(np.abs(np.fft.rfft(late,  n_fft))) * SR / n_fft)

            assert f_late > f_early, \
                (f"semitones={semitones}: chirp sweep direction reversed "
                 f"(early={f_early:.0f}Hz, late={f_late:.0f}Hz)")
