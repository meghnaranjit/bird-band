"""
Segment bird recordings into syllable-length grains.

Strategy: energy-envelope syllable segmentation (onset + offset detection).
Each grain = one continuous vocal event, separated by silence.
This is far preferable to arbitrary fixed-length windows because:
  - grains are complete, recognisable calls / syllables
  - no mid-call cuts; no silent padding eating up grain length
  - duration is naturalistic (variable, 100 ms – 1500 ms)

Algorithm
─────────
1. Compute PCEN-smoothed RMS energy envelope (10 ms frames).
2. Threshold at THRESHOLD_DB below the recording's peak level.
3. Find contiguous above-threshold regions (vocal events).
4. Merge events separated by gaps < MIN_SILENCE_MS.
5. Add PRE/POST margin so the attack transient isn't clipped.
6. Discard events shorter than MIN_GRAIN_MS or longer than MAX_GRAIN_MS.
"""

import uuid
import warnings
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr
import pandas as pd
from pathlib import Path
from scipy import signal
from tqdm import tqdm

GRAINS_DIR    = Path(__file__).parent.parent / "data" / "grains"
META_PATH     = Path(__file__).parent.parent / "data" / "metadata.csv"
DOWNLOAD_META = Path(__file__).parent.parent / "data" / "download_meta.csv"

SR             = 22050
MIN_GRAIN_MS   = 150    # absolute floor; anything shorter isn't a recognisable call
MAX_GRAIN_MS   = 1500   # cap very long continuous passages
THRESHOLD_DB   = -38    # dB below recording peak to define "silence"
MIN_SILENCE_MS = 60     # gaps shorter than this merge neighbouring events
PRE_MS         = 20     # ms of pre-event context to include
POST_MS        = 20     # ms of post-event tail


def _load(path: str) -> np.ndarray | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            y, _ = librosa.load(path, sr=SR, mono=True)
            return y
        except Exception as e:
            print(f"  [warn] load failed {path}: {e}")
            return None


def _denoise(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Two-stage denoising applied to the full recording before segmentation:
      1. 4th-order Butterworth high-pass at 200 Hz — removes rumble, wind, handling noise.
      2. Spectral subtraction (noisereduce) — estimates time-varying background
         noise profile and subtracts it. prop_decrease=0.8 keeps naturalness.
    """
    # High-pass at 80 Hz: removes rumble and handling noise while preserving
    # any low-frequency content in the grain (some birds have calls near 100 Hz).
    b, a = signal.butter(4, 80.0 / (sr / 2.0), btype="high")
    y = signal.filtfilt(b, a, y).astype(np.float32)

    # Spectral subtraction — use first 0.5 s as noise reference if available
    # (Xeno-canto recordings often start with ambient background before the bird)
    noise_ref = y[: int(sr * 0.5)] if len(y) > sr else y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = nr.reduce_noise(y=y, y_noise=noise_ref, sr=sr,
                            stationary=False, prop_decrease=0.9).astype(np.float32)
    return y


def _syllable_boundaries(y: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """
    Return list of (start_sample, end_sample) for each vocal event in y.
    Uses energy thresholding with gap-merging.
    """
    frame_hop  = int(sr * 0.005)   # 5 ms frame step
    frame_len  = int(sr * 0.020)   # 20 ms analysis window

    # Per-Channel Energy Normalisation is robust to background noise levels
    energy = librosa.feature.rms(y=y, frame_length=frame_len,
                                 hop_length=frame_hop)[0]
    if energy.max() < 1e-8:
        return []

    energy_db  = librosa.amplitude_to_db(energy, ref=energy.max())
    is_voiced  = energy_db > THRESHOLD_DB

    # Convert frame indices → sample indices
    min_sil    = int(MIN_SILENCE_MS / 1000 * sr / frame_hop)   # frames
    pre_samp   = int(PRE_MS  / 1000 * sr)
    post_samp  = int(POST_MS / 1000 * sr)
    min_samp   = int(MIN_GRAIN_MS / 1000 * sr)
    max_samp   = int(MAX_GRAIN_MS / 1000 * sr)

    # ── run-length encode voiced/silent frames ────────────────────────────
    # Find contiguous voiced runs and merge gaps below min_sil
    runs: list[tuple[bool, int, int]] = []   # (voiced, start_frame, end_frame)
    start = 0
    for i in range(1, len(is_voiced)):
        if is_voiced[i] != is_voiced[i - 1]:
            runs.append((bool(is_voiced[start]), start, i))
            start = i
    runs.append((bool(is_voiced[start]), start, len(is_voiced)))

    # Merge short silent gaps between voiced regions
    merged: list[tuple[int, int]] = []  # (start_frame, end_frame) of events
    active_start: int | None = None

    for voiced, s, e in runs:
        if voiced:
            if active_start is None:
                active_start = s
            active_end = e
        else:
            if active_start is not None:
                gap = e - s
                if gap < min_sil:
                    # keep active, bridge the gap
                    active_end = e
                else:
                    merged.append((active_start, active_end))
                    active_start = None

    if active_start is not None:
        merged.append((active_start, active_end))

    # Convert to sample indices, add margins, apply length constraints
    boundaries = []
    n = len(y)
    for sf_idx, ef_idx in merged:
        s = max(0,     sf_idx * frame_hop - pre_samp)
        e = min(n - 1, ef_idx * frame_hop + post_samp)
        dur = e - s
        if dur < min_samp:
            continue
        if dur > max_samp:
            # Slice into max_samp chunks rather than discarding
            cursor = s
            while cursor + min_samp < e:
                boundaries.append((cursor, min(cursor + max_samp, e)))
                cursor += max_samp
        else:
            boundaries.append((s, e))

    return boundaries


def _process_file(rec: pd.Series, existing_ids: set) -> list[dict]:
    y = _load(rec["local_path"])
    if y is None:
        return []

    y = _denoise(y, SR)

    boundaries = _syllable_boundaries(y, SR)
    if not boundaries:
        # Fallback: treat whole file as one grain if it's the right length
        dur_ms = len(y) / SR * 1000
        if MIN_GRAIN_MS <= dur_ms <= MAX_GRAIN_MS:
            boundaries = [(0, len(y))]
        else:
            return []

    rows = []
    for start, end in boundaries:
        grain_id = str(uuid.uuid4())[:8]
        while grain_id in existing_ids:
            grain_id = str(uuid.uuid4())[:8]
        existing_ids.add(grain_id)

        g = y[start:end]
        peak = np.abs(g).max()
        if peak > 0:
            g = g / peak * 0.9

        out_path = GRAINS_DIR / f"{grain_id}.wav"
        sf.write(str(out_path), g, SR)

        rows.append({
            "grain_id":    grain_id,
            "species":     rec["species"],
            "common_name": rec.get("common_name", ""),
            "xc_id":       rec["xc_id"],
            "source_file": rec["local_path"],
            "start_ms":    round(start / SR * 1000),
            "duration_ms": round((end - start) / SR * 1000),
            "grain_path":  str(out_path),
        })

    return rows


def run(download_meta_path: str | Path = DOWNLOAD_META,
        resume: bool = True) -> pd.DataFrame:
    GRAINS_DIR.mkdir(parents=True, exist_ok=True)

    dl_meta = pd.read_csv(download_meta_path)
    print(f"Processing {len(dl_meta)} recordings with syllable segmentation...")

    existing_ids: set = set()
    all_rows: list[dict] = []

    if resume and META_PATH.exists():
        existing       = pd.read_csv(META_PATH)
        existing_ids   = set(existing["grain_id"].tolist())
        already_done   = set(existing["xc_id"].astype(str).tolist())
        all_rows       = existing.to_dict("records")
        dl_meta        = dl_meta[~dl_meta["xc_id"].astype(str).isin(already_done)]
        print(f"Resuming: {len(existing_ids)} grains extracted, "
              f"{len(dl_meta)} recordings remaining")

    for _, rec in tqdm(dl_meta.iterrows(), total=len(dl_meta), desc="Segmenting"):
        all_rows.extend(_process_file(rec, existing_ids))

    meta = pd.DataFrame(all_rows)
    meta.to_csv(META_PATH, index=False)
    print(f"\nExtracted {len(meta)} total grains → {META_PATH}")
    if len(meta):
        print("Duration stats (ms):")
        print(meta["duration_ms"].describe().round(1).to_string())
    return meta


if __name__ == "__main__":
    meta = run()
    if len(meta):
        import matplotlib.pyplot as plt
        meta["duration_ms"].hist(bins=50)
        plt.xlabel("duration (ms)")
        plt.title("Grain duration distribution")
        plt.tight_layout()
        plt.savefig("grain_durations.png", dpi=100)
        print("Histogram → grain_durations.png")
