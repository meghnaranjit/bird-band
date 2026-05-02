"""
Build a FAISS nearest-neighbor index from grain embeddings.
Also fits a StandardScaler on the corpus and saves it alongside the index
so that query vectors (from mosaic.py) can be normalised consistently.
"""

import pickle
import numpy as np
import faiss
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

EMBEDDINGS_DIR  = Path(__file__).parent.parent / "embeddings"
INDEX_DIR       = Path(__file__).parent.parent / "index"
META_PATH       = Path(__file__).parent.parent / "data" / "metadata.csv"

EMBED_PATH      = EMBEDDINGS_DIR / "grain_embeddings.npy"
IDS_PATH        = EMBEDDINGS_DIR / "grain_ids.npy"
INDEX_PATH      = INDEX_DIR / "grains.index"
INDEX_META_PATH = INDEX_DIR / "index_meta.csv"
SCALER_PATH     = INDEX_DIR / "scaler.pkl"


def build() -> faiss.IndexFlatL2:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    raw        = np.load(str(EMBED_PATH)).astype(np.float32)
    grain_ids  = np.load(str(IDS_PATH), allow_pickle=True)

    # Z-score normalise so features with different scales contribute equally
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw).astype(np.float32)

    # L2-normalise → cosine similarity via FAISS L2
    norms  = np.linalg.norm(scaled, axis=1, keepdims=True)
    norms  = np.where(norms == 0, 1.0, norms)
    normed = (scaled / norms).astype(np.float32)

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved → {SCALER_PATH}")

    dim = normed.shape[1]
    print(f"Building FAISS flat index: {len(normed)} vectors × {dim} dims")
    index = faiss.IndexFlatL2(dim)
    index.add(normed)
    faiss.write_index(index, str(INDEX_PATH))
    print(f"Index saved → {INDEX_PATH}")

    # Build index_meta: ordered rows matching FAISS positions
    meta_all  = pd.read_csv(META_PATH)
    id_to_row = meta_all.set_index("grain_id")
    rows = []
    for gid in grain_ids:
        gid = str(gid)
        if gid in id_to_row.index:
            row = id_to_row.loc[gid]
            rows.append({
                "grain_id":    gid,
                "species":     row["species"],
                "common_name": row.get("common_name", ""),
                "grain_path":  row["grain_path"],
                "duration_ms": row["duration_ms"],
                "f0":          row.get("f0", 0.0),
            })
        else:
            rows.append({"grain_id": gid, "species": "", "common_name": "",
                         "grain_path": "", "duration_ms": 0, "f0": 0.0})

    index_meta = pd.DataFrame(rows)
    index_meta.to_csv(INDEX_META_PATH, index=False)
    print(f"Index metadata saved → {INDEX_META_PATH}")
    return index


def load_index() -> tuple[faiss.IndexFlatL2, pd.DataFrame, object]:
    index  = faiss.read_index(str(INDEX_PATH))
    meta   = pd.read_csv(INDEX_META_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return index, meta, scaler


if __name__ == "__main__":
    build()
    index, meta, _ = load_index()
    print(f"\nLoaded index: {index.ntotal} vectors")
    print(meta["species"].value_counts().head(10).to_string())
