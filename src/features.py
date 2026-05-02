"""
Grain feature extraction for cross-domain timbral similarity matching.

Design goals
────────────
1. Cross-domain robustness — features must be meaningful when comparing
   music frames (violin, piano, voice) against bird/insect calls. MFCCs
   capture vocal-tract / instrument-body resonance and are domain-specific;
   they are excluded from the FAISS embedding.

2. Perceptually salient dimensions only:
     - Spectral centroid   → brightness / pitch height
     - Spectral bandwidth  → tonal spread
     - Spectral flatness   → tonal vs noisy character
     - RMS energy          → loudness envelope
     - Zero-crossing rate  → texture / noisiness
   These five are computed per temporal segment so the FAISS vector
   captures how each property *evolves* over the grain.

3. Global pitch-class fingerprint — chroma (12 bins) captures harmonic
   content in a way that transfers across instruments and species.

4. Harmonic structure — spectral contrast (7 bands) distinguishes
   harmonic-rich from noise-like signals at different frequency scales.

5. DTW sequences — delta-MFCC trajectory is kept separately for DTW
   re-ranking (it captures temporal shape and is still useful within the
   domain of bird/insect calls vs music after FAISS pre-filtering).

6. F0 stored separately — used for pitch-shift at playback, not matching.
"""

import warnings
import numpy as np
import librosa
from numpy.typing import NDArray

SR           = 22050
N_MFCC       = 13     # kept only for DTW sequences, not in FAISS vector
N_CHROMA     = 12
N_CONTRAST   = 7
N_SEGS       = 8      # temporal windows — more resolution than before
HOP          = 256    # ~12 ms at 22050 Hz
MIN_GRAIN_MS = 150

# Per segment: centroid(1) + bandwidth(1) + flatness(1) + rms(1) + zcr(1) = 5
# N_SEGS × 5 = 40
# Global chroma: 12
# Global spectral contrast: 7
# Total: 59
_PER_SEG     = 5
FEATURE_DIM  = N_SEGS * _PER_SEG + N_CHROMA + N_CONTRAST


def _load(path: str) -> NDArray | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, _ = librosa.load(path, sr=SR, mono=True)
        return y
    except Exception:
        return None


def _delta_safe(mfcc: NDArray) -> NDArray:
    T = mfcc.shape[1]
    w = min(9, T if T % 2 == 1 else T - 1)
    w = max(w, 3)
    return librosa.feature.delta(mfcc, width=w)


def extract(audio_path: str, min_dur_ms: float = 300.0) -> dict | None:
    """
    Extract features from one grain file.

    Returns dict with:
      'vec'      : (FEATURE_DIM,) float32   — cross-domain FAISS embedding
      'mfcc_seq' : (T, N_MFCC) float32      — delta-MFCC trajectory for DTW
      'f0'       : float                    — median F0 in Hz; 0.0 if unvoiced
    or None if the grain is too short / silent.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _extract_inner(audio_path, min_dur_ms)


def _extract_inner(audio_path: str, min_dur_ms: float) -> dict | None:
    y = _load(audio_path)
    if y is None:
        return None

    dur_ms = len(y) / SR * 1000
    if dur_ms < min_dur_ms or np.abs(y).max() < 1e-6:
        return None

    n = len(y)

    # ── Per-frame feature arrays ────────────────────────────────────────────
    cent  = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=HOP)[0]
    bw    = librosa.feature.spectral_bandwidth(y=y, sr=SR, hop_length=HOP)[0]
    flat  = librosa.feature.spectral_flatness(y=y, hop_length=HOP)[0]
    rms   = librosa.feature.rms(y=y, frame_length=512, hop_length=HOP)[0]
    zcr   = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP)[0]

    # Normalise to roughly [0, 1] so no single feature dominates before scaling
    nyq   = SR / 2.0
    cent  = cent / nyq
    bw    = bw   / nyq
    # flat and zcr already in [0, 1]; rms is small positive — leave raw for scaler

    T = min(len(cent), len(bw), len(flat), len(rms), len(zcr))
    cent, bw, flat, rms, zcr = cent[:T], bw[:T], flat[:T], rms[:T], zcr[:T]

    # ── Segment-wise temporal features ──────────────────────────────────────
    seg_vecs = []
    edges = np.linspace(0, T, N_SEGS + 1, dtype=int)
    for s in range(N_SEGS):
        s0, s1 = edges[s], max(edges[s] + 1, edges[s + 1])
        seg_vecs.extend([
            cent[s0:s1].mean(),
            bw  [s0:s1].mean(),
            flat[s0:s1].mean(),
            rms [s0:s1].mean(),
            zcr [s0:s1].mean(),
        ])

    temporal = np.array(seg_vecs, dtype=np.float32)   # (N_SEGS * 5,)

    # ── Global chroma — pitch-class fingerprint ─────────────────────────────
    chroma = librosa.feature.chroma_stft(
        y=y, sr=SR, hop_length=HOP, n_fft=512).mean(axis=1).astype(np.float32)

    # ── Global spectral contrast — harmonic structure per band ───────────────
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=SR, hop_length=HOP).mean(axis=1).astype(np.float32)  # (7,)

    vec = np.concatenate([temporal, chroma, contrast])  # (FEATURE_DIM,)

    # ── DTW sequence: delta-MFCCs (kept for DTW re-ranking only) ────────────
    mfcc     = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, hop_length=HOP)
    mfcc_seq = _delta_safe(mfcc).T.astype(np.float32)   # (T, N_MFCC)

    # ── F0 ───────────────────────────────────────────────────────────────────
    try:
        f0_vals = librosa.yin(y, fmin=80, fmax=8000, sr=SR, hop_length=HOP)
        voiced  = f0_vals[(f0_vals > 80) & (f0_vals < 8000)]
        f0      = float(np.median(voiced)) if len(voiced) > len(f0_vals) * 0.2 else 0.0
    except Exception:
        f0 = 0.0

    return {"vec": vec, "mfcc_seq": mfcc_seq, "f0": f0}
