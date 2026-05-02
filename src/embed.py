"""
Extract features for all grains and save:
  embeddings/grain_embeddings.npy   — (N, FEATURE_DIM) float32 for FAISS
  embeddings/grain_ids.npy          — (N,) grain ID strings
  embeddings/mfcc_seqs.pkl          — {grain_id: (T, N_MFCC) float32} for DTW
  data/metadata.csv                 — updated with 'f0' column
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import extract, FEATURE_DIM, MIN_GRAIN_MS

EMBEDDINGS_DIR = Path(__file__).parent.parent / "embeddings"
META_PATH      = Path(__file__).parent.parent / "data" / "metadata.csv"
EMBED_PATH     = EMBEDDINGS_DIR / "grain_embeddings.npy"
IDS_PATH       = EMBEDDINGS_DIR / "grain_ids.npy"
SEQS_PATH      = EMBEDDINGS_DIR / "mfcc_seqs.pkl"


def run(meta_path: str | Path = META_PATH, resume: bool = True) -> None:
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(meta_path)

    # ── Resume logic ────────────────────────────────────────────────────────
    already_done: set = set()
    existing_embeddings: list[np.ndarray] = []
    existing_ids: list[str] = []
    existing_seqs: dict[str, np.ndarray] = {}

    if resume and EMBED_PATH.exists() and IDS_PATH.exists():
        loaded_ids  = np.load(str(IDS_PATH), allow_pickle=True)
        loaded_embs = np.load(str(EMBED_PATH))
        if len(loaded_ids) > 0 and loaded_embs.shape[1] == FEATURE_DIM:
            existing_ids   = list(loaded_ids)
            existing_embeddings = list(loaded_embs)
            already_done   = set(existing_ids)
            if SEQS_PATH.exists():
                with open(SEQS_PATH, "rb") as f:
                    existing_seqs = pickle.load(f)
            print(f"Resuming: {len(already_done)} embeddings already computed")
        else:
            print("Feature dimension changed — recomputing all embeddings.")

    failed     = 0
    new_embeddings: list[np.ndarray] = []
    new_ids:        list[str]        = []
    new_seqs:       dict             = {}
    new_f0s:        dict             = {}

    pending = meta[~meta["grain_id"].isin(already_done)]
    print(f"Computing features for {len(pending)} grains "
          f"(min_dur={MIN_GRAIN_MS}ms, dim={FEATURE_DIM})…")

    for _, row in tqdm(pending.iterrows(), total=len(pending), desc="Embedding"):
        result = extract(row["grain_path"], min_dur_ms=MIN_GRAIN_MS)
        if result is not None:
            new_embeddings.append(result["vec"])
            new_ids.append(row["grain_id"])
            new_seqs[row["grain_id"]]  = result["mfcc_seq"]
            new_f0s[row["grain_id"]]   = result["f0"]
        else:
            failed += 1

    # ── Persist ─────────────────────────────────────────────────────────────
    all_ids        = existing_ids + new_ids
    all_embeddings = existing_embeddings + new_embeddings
    all_seqs       = {**existing_seqs, **new_seqs}

    np.save(str(EMBED_PATH), np.array(all_embeddings, dtype=np.float32))
    np.save(str(IDS_PATH),   np.array(all_ids))

    with open(SEQS_PATH, "wb") as f:
        pickle.dump(all_seqs, f, protocol=4)

    # Write F0 back into metadata CSV
    all_f0s = {**{gid: existing_seqs.get(gid, {}) for gid in existing_ids},
               **new_f0s}
    if new_f0s:
        meta["f0"] = meta["grain_id"].map(
            {**{gid: 0.0 for gid in existing_ids}, **new_f0s}
        ).fillna(0.0)
        meta.to_csv(meta_path, index=False)

    if failed:
        print(f"  {failed} grains skipped (too short / silent)")

    arr = np.array(all_embeddings)
    print(f"\nSaved {len(all_ids)} embeddings, shape {arr.shape}")
    print(f"  MFCC sequences: {len(all_seqs)} grains")
    print(f"  → {EMBED_PATH}")
    print(f"  → {SEQS_PATH}")


if __name__ == "__main__":
    run()
