"""
Audio mosaicing engine — v2.

Improvements over v1
────────────────────
• Syllable-length grains (no arbitrary 300 ms cuts)
• Pitch-independent FAISS matching (delta-MFCC trajectory features)
• DTW re-ranking of top-K candidates for duration independence
• Pitch correction: detected F0 of each input frame → pitch-shift the
  selected grain to match, using Rubber Band (or the built-in PV as fallback)
• Time-stretch grain to fill the output frame window (Rubber Band)

Matching pipeline per frame
────────────────────────────
1. Extract delta-MFCC sequence from input frame
2. Build embedding vector → L2-normalise → FAISS top-K
3. DTW re-rank top-K using full MFCC trajectory
4. Estimate input frame F0; compute semitone diff vs grain F0
5. Pitch-shift + time-stretch grain (Rubber Band / PV fallback)
6. Overlap-add into output buffer
"""

import os
import pickle
import tempfile
import warnings
import numpy as np
import soundfile as sf
import librosa
import faiss
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import extract, FEATURE_DIM, N_MFCC, HOP, SR as FEAT_SR

# ── pitch correction backend ─────────────────────────────────────────────────
try:
    import pyrubberband as rb
    _HAS_RB = True
except ImportError:
    _HAS_RB = False

from pv import pitch_shift as _pv_pitch_shift, time_stretch as _pv_time_stretch

# ── paths ─────────────────────────────────────────────────────────────────────
INDEX_DIR       = Path(__file__).parent.parent / "index"
INDEX_PATH      = INDEX_DIR / "grains.index"
INDEX_META_PATH = INDEX_DIR / "index_meta.csv"
SCALER_PATH     = INDEX_DIR / "scaler.pkl"
SEQS_PATH       = Path(__file__).parent.parent / "embeddings" / "mfcc_seqs.pkl"

SR           = FEAT_SR
FRAME_MS     = 300     # fallback frame size when onset detection finds nothing
CROSSFADE_MS = 30
TOP_K        = 30      # FAISS candidates before DTW re-ranking
DTW_K        = 10      # keep this many after DTW, pick closest F0 match

# Timepitch limits — beyond these the bird call becomes unrecognisable
MAX_PITCH_SEMITONES = 12.0   # ±1 octave
MAX_STRETCH_RATIO   = 1.5    # 0.67×–1.5×; beyond this calls blur or chipmunk


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_index():
    index = faiss.read_index(str(INDEX_PATH))
    meta  = pd.read_csv(INDEX_META_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(SEQS_PATH, "rb") as f:
        mfcc_seqs = pickle.load(f)
    return index, meta, scaler, mfcc_seqs


def _embed_frame(y: np.ndarray, scaler) -> np.ndarray | None:
    """Embed a raw audio frame into the FAISS query space."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        sf.write(tmp.name, y, SR)
        result = extract(tmp.name, min_dur_ms=0)   # no min-dur for query frames
    finally:
        tmp.close()
        os.unlink(tmp.name)
    if result is None:
        return None
    vec = scaler.transform(result["vec"].reshape(1, -1)).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def _mfcc_seq_for_frame(y: np.ndarray) -> np.ndarray:
    """Delta-MFCC sequence from a raw audio frame for DTW."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mfcc = librosa.feature.mfcc(y=y.astype(np.float32), sr=SR,
                                    n_mfcc=N_MFCC, hop_length=HOP)
        T = mfcc.shape[1]
        w = min(9, T if T % 2 == 1 else max(T - 1, 3))
        w = max(w, 3)
        dmfcc = librosa.feature.delta(mfcc, width=w)
    return dmfcc.T.astype(np.float32)   # (T, N_MFCC)


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    DTW distance with a Sakoe-Chiba band (±20% of the longer sequence).
    Returns path-normalised distance so different-length pairs are comparable.
    """
    n, m   = len(a), len(b)
    band   = max(abs(n - m), int(0.2 * max(n, m)), 1)
    INF    = 1e9
    d      = np.full((n + 1, m + 1), INF, dtype=np.float32)
    d[0, 0] = 0.0

    for i in range(1, n + 1):
        j0 = max(1, i - band)
        j1 = min(m + 1, i + band + 1)
        for j in range(j0, j1):
            cost      = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            d[i, j]   = cost + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])

    return float(d[n, m]) / (n + m)


def _estimate_f0(y: np.ndarray) -> float:
    """
    Median F0 in Hz, but only when the frame is likely monophonic.

    Polyphonic frames (chords, dense mixes) have high spectral flatness and
    low harmonicity — YIN returns unreliable results there, so we return 0.0
    and skip pitch correction rather than shift based on a spurious estimate.
    """
    if len(y) < 512:
        return 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Polyphony gate: spectral flatness > 0.1 means the spectrum is too
            # noise-like / chord-like for reliable monophonic F0 extraction
            flatness = float(librosa.feature.spectral_flatness(y=y).mean())
            if flatness > 0.1:
                return 0.0
            f0 = librosa.yin(y, fmin=80, fmax=8000, sr=SR, hop_length=HOP)
        voiced = f0[(f0 > 80) & (f0 < 8000)]
        # Also require high voiced fraction — ambiguous frames get skipped
        if len(voiced) < len(f0) * 0.4:
            return 0.0
        return float(np.median(voiced))
    except Exception:
        return 0.0


def _load_grain(path: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def _pitch_and_stretch(grain: np.ndarray, semitones: float,
                        target_samples: int) -> np.ndarray:
    """
    Pitch-shift by semitones then time-stretch to target_samples.
    Uses Rubber Band when available, falls back to PV.
    Pitch and stretch are capped at MAX_PITCH_SEMITONES / MAX_STRETCH_RATIO so
    the bird call stays recognisable. When the required shift exceeds the cap,
    the grain plays at a slightly wrong pitch rather than being mangled.
    """
    # ── pitch shift (capped) ─────────────────────────────────────────────
    semitones = float(np.clip(semitones, -MAX_PITCH_SEMITONES, MAX_PITCH_SEMITONES))
    if abs(semitones) > 0.5:
        if _HAS_RB:
            pitched = rb.pitch_shift(grain.astype(np.float64), SR, semitones).astype(np.float32)
        else:
            pitched = _pv_pitch_shift(grain, SR, semitones)
    else:
        pitched = grain.copy()

    # ── time stretch to fill frame (capped) ──────────────────────────────
    ratio = target_samples / max(len(pitched), 1)
    ratio = float(np.clip(ratio, 1.0 / MAX_STRETCH_RATIO, MAX_STRETCH_RATIO))

    if abs(ratio - 1.0) > 0.02:
        if _HAS_RB:
            stretched = rb.time_stretch(pitched.astype(np.float64), SR, ratio).astype(np.float32)
        else:
            stretched = _pv_time_stretch(pitched, ratio)
    else:
        stretched = pitched

    # Trim to target, or loop the grain to fill (no zero-padding / silence holes)
    if len(stretched) >= target_samples:
        return stretched[:target_samples]
    # Loop: tile then crossfade the loop point to avoid a click
    repeats = -(-target_samples // len(stretched)) + 1   # ceiling + 1
    looped  = np.tile(stretched, repeats)[:target_samples]
    lf = min(int(0.01 * SR), len(stretched) // 2)        # 10 ms loop-point fade
    if lf > 1:
        t = np.linspace(0.0, np.pi / 2.0, lf, dtype=np.float32)
        looped[len(stretched) - lf : len(stretched)] *= np.cos(t)
        looped[len(stretched)       : len(stretched) + lf] *= np.sin(t)
    return looped


def _crossfade(a: np.ndarray, b: np.ndarray, fade: int) -> np.ndarray:
    fade = min(fade, len(a), len(b))
    t        = np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)
    fade_out = np.cos(t)
    fade_in  = np.sin(t)
    out = a.copy()
    out[-fade:] *= fade_out
    bc  = b.copy()
    bc[:fade]   *= fade_in
    return np.concatenate([out[:-fade], out[-fade:] + bc[:fade], bc[fade:]])


# ── public API ────────────────────────────────────────────────────────────────

MIN_FRAME_SAMP = int(150  / 1000 * FEAT_SR)   # 150 ms — too short to embed well
MAX_FRAME_SAMP = int(2000 / 1000 * FEAT_SR)   # 2 s — split beyond this
FALLBACK_FRAME = int(400  / 1000 * FEAT_SR)   # fallback window for silent/drone input


def _onset_frames(y: np.ndarray, sr: int) -> list[np.ndarray]:
    """
    Segment input audio at onset boundaries — works across all music styles:
    rhythmic, melodic, ambient, rubato, atonal.

    For rhythmic music onsets align with beats; for melodic/ambient music they
    detect actual acoustic events. Segments shorter than MIN_FRAME_SAMP are
    accumulated into their neighbour; segments longer than MAX_FRAME_SAMP are
    split at their energy-weighted midpoint.

    Falls back to fixed 400 ms windows when no onsets are detected (drones,
    silence, or very sparse signals).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            onset_samps = librosa.onset.onset_detect(
                y=y, sr=sr, units="samples",
                hop_length=512,
                backtrack=True,       # snap onset to energy trough before peak
                normalize=True,
            )
        except Exception:
            onset_samps = np.array([], dtype=int)

    if len(onset_samps) < 2:
        # No clear onsets — fixed windows (drone / silence / pure noise)
        boundaries = list(range(0, len(y), FALLBACK_FRAME)) + [len(y)]
    else:
        boundaries = [0] + [int(s) for s in onset_samps] + [len(y)]
        boundaries = sorted(set(boundaries))

    # Build raw onset-to-onset segments
    segments: list[np.ndarray] = []
    for i in range(len(boundaries) - 1):
        seg = y[boundaries[i]: boundaries[i + 1]]
        if len(seg) > 0:
            segments.append(seg)

    # Accumulate short segments until we reach MIN_FRAME_SAMP
    merged: list[np.ndarray] = []
    acc: list[np.ndarray] = []
    acc_len = 0
    for seg in segments:
        acc.append(seg)
        acc_len += len(seg)
        if acc_len >= MIN_FRAME_SAMP:
            merged.append(np.concatenate(acc))
            acc, acc_len = [], 0
    if acc:
        if merged:
            merged[-1] = np.concatenate([merged[-1]] + acc)
        else:
            merged.append(np.concatenate(acc))

    # Split segments that are too long at the energy trough nearest the midpoint
    result: list[np.ndarray] = []
    for seg in merged:
        if len(seg) <= MAX_FRAME_SAMP:
            result.append(seg)
        else:
            # Find lowest RMS in a window around the midpoint
            mid = len(seg) // 2
            search = max(MIN_FRAME_SAMP, mid - int(0.3 * len(seg)))
            search_end = min(len(seg) - MIN_FRAME_SAMP, mid + int(0.3 * len(seg)))
            if search_end > search:
                rms_win = 512
                rms_vals = np.array([
                    float(np.sqrt(np.mean(seg[p:p + rms_win] ** 2)))
                    for p in range(search, search_end, 256)
                ])
                split = search + np.argmin(rms_vals) * 256
            else:
                split = mid
            result.append(seg[:split])
            result.append(seg[split:])

    return result


def mosaic(input_path: str, output_path: str,
           frame_ms: int = FRAME_MS,       # used only as fallback if beat track fails
           crossfade_ms: int = CROSSFADE_MS,
           top_k: int = TOP_K) -> None:
    """
    Render input_path as a bird-grain mosaicing.
    Input is segmented at beat boundaries so each frame is a musical unit.
    Each frame is matched to the closest bird syllable in timbral + temporal
    character, then pitch-corrected and time-stretched to fill the beat.
    """
    print(f"Loading index…")
    index, meta, scaler, mfcc_seqs = _load_index()
    print(f"  {index.ntotal} grains | {'Rubber Band' if _HAS_RB else 'PV fallback'} "
          f"for pitch/time correction")

    print(f"Loading input: {input_path}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_in, _ = librosa.load(input_path, sr=SR, mono=True)

    crossfade_samp = int(crossfade_ms / 1000 * SR)
    frames         = _onset_frames(y_in, SR)

    durations_ms = [round(len(f) / SR * 1000) for f in frames]
    print(f"Onset segmentation: {len(frames)} frames — "
          f"min {min(durations_ms)} ms · median {int(np.median(durations_ms))} ms · "
          f"max {max(durations_ms)} ms")

    chunks: list[np.ndarray] = []
    stats = {"failed_embed": 0, "no_dtw": 0, "pitch_corrected": 0}

    for frame in tqdm(frames, desc="Mosaicing"):
        frame_samp = len(frame)   # beat-length target for time-stretching

        # ── 1. Embed frame ────────────────────────────────────────────────
        q_vec = _embed_frame(frame, scaler)
        if q_vec is None:
            chunks.append(np.zeros(frame_samp, dtype=np.float32))
            stats["failed_embed"] += 1
            continue

        # ── 2. FAISS top-K ────────────────────────────────────────────────
        _, idxs = index.search(q_vec, min(top_k, index.ntotal))
        candidates = meta.iloc[idxs[0]]

        # ── 3. DTW re-ranking ─────────────────────────────────────────────
        q_seq = _mfcc_seq_for_frame(frame)
        dtw_scores: list[tuple[float, int]] = []
        for pos, (_, row) in enumerate(candidates.iterrows()):
            gid = row["grain_id"]
            if gid in mfcc_seqs:
                dist = _dtw_distance(q_seq, mfcc_seqs[gid])
                dtw_scores.append((dist, pos))

        if not dtw_scores:
            stats["no_dtw"] += 1
            best_row = candidates.iloc[0]
        else:
            dtw_scores.sort(key=lambda x: x[0])
            top_dtw = [candidates.iloc[p] for _, p in dtw_scores[:DTW_K]]

            # ── 4. F0 pitch matching among DTW finalists ──────────────────
            frame_f0 = _estimate_f0(frame)
            if frame_f0 > 0:
                def f0_semitones(row):
                    g_f0 = float(row.get("f0", 0) or 0)
                    if g_f0 <= 0:
                        return 9999.0
                    return abs(12 * np.log2(frame_f0 / g_f0))

                # Prefer grains already within pitch tolerance — no heavy shifting needed
                in_range = [r for r in top_dtw if f0_semitones(r) <= MAX_PITCH_SEMITONES]
                if in_range:
                    best_row = min(in_range, key=f0_semitones)
                else:
                    # Nothing in range — pick least-bad option (still capped when played)
                    best_row = min(top_dtw, key=f0_semitones)
            else:
                best_row = top_dtw[0]

        # ── 5. Load grain + pitch-correct + time-stretch ──────────────────
        grain = _load_grain(best_row["grain_path"])

        frame_f0 = _estimate_f0(frame)
        grain_f0 = float(best_row.get("f0", 0) or 0)

        if frame_f0 > 0 and grain_f0 > 0:
            semitones = 12 * np.log2(frame_f0 / grain_f0)
            semitones = float(np.clip(semitones, -24, 24))
            stats["pitch_corrected"] += 1
        else:
            semitones = 0.0

        grain_out = _pitch_and_stretch(grain, semitones, frame_samp)

        # Scale grain to match input frame RMS so dynamics are preserved.
        # Use a noise floor so near-silent frames don't amplify hiss.
        frame_rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        grain_rms = float(np.sqrt(np.mean(grain_out ** 2)))
        NOISE_FLOOR = 0.002   # ~−54 dBFS; below this treat as silence
        if grain_rms > 1e-6 and frame_rms > NOISE_FLOOR:
            grain_out = grain_out * (frame_rms / grain_rms)
        elif grain_rms > 1e-6:
            grain_out = grain_out * (NOISE_FLOOR / grain_rms)
        grain_out = np.clip(grain_out, -0.95, 0.95)

        chunks.append(grain_out)

    # ── Overlap-add with crossfade ─────────────────────────────────────────
    if not chunks:
        print("No output produced.")
        return

    result = chunks[0]
    for chunk in chunks[1:]:
        result = _crossfade(result, chunk, crossfade_samp)

    peak = np.abs(result).max()
    if peak > 0:
        result = result / peak * 0.85

    sf.write(output_path, result, SR)
    print(f"\nOutput → {output_path}")
    print(f"  Duration: {len(result)/SR:.1f}s")
    print(f"  Pitch-corrected frames: {stats['pitch_corrected']}/{len(frames)}")
    print(f"  Failed embed: {stats['failed_embed']}  |  No DTW seq: {stats['no_dtw']}")


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) < 3:
        print("Usage: python mosaic.py <input> <output> [frame_ms]")
        _sys.exit(1)
    frame_ms = int(_sys.argv[3]) if len(_sys.argv) > 3 else FRAME_MS
    mosaic(_sys.argv[1], _sys.argv[2], frame_ms=frame_ms)
