"""
Run UMAP on grain embeddings and export a JSON file for the UI.
Output: ui/points.json with {grain_id, x, y, species, common_name, duration_ms, grain_path}
"""

import json
import numpy as np
import pandas as pd
import umap
from pathlib import Path
from sklearn.preprocessing import StandardScaler

EMBEDDINGS_DIR = Path(__file__).parent.parent / "embeddings"
EMBED_PATH = EMBEDDINGS_DIR / "grain_embeddings.npy"
IDS_PATH = EMBEDDINGS_DIR / "grain_ids.npy"
COORDS_PATH = EMBEDDINGS_DIR / "umap_coords.npy"

META_PATH = Path(__file__).parent.parent / "data" / "metadata.csv"
UI_DIR = Path(__file__).parent.parent / "ui"
POINTS_PATH = UI_DIR / "points.json"


def run(n_neighbors: int = 15, min_dist: float = 0.1,
        subsample: int | None = None) -> np.ndarray:
    """
    Fit UMAP on embeddings. Returns (N, 2) array of 2D coordinates.
    subsample: if set, randomly sample N grains for faster iteration.
    """
    UI_DIR.mkdir(exist_ok=True)

    embeddings = np.load(str(EMBED_PATH)).astype(np.float32)
    grain_ids = np.load(str(IDS_PATH), allow_pickle=True)
    meta = pd.read_csv(META_PATH).set_index("grain_id")

    if subsample and subsample < len(embeddings):
        idx = np.random.choice(len(embeddings), subsample, replace=False)
        embeddings = embeddings[idx]
        grain_ids = grain_ids[idx]
        print(f"Subsampled to {subsample} grains")

    print(f"Normalizing {len(embeddings)} embeddings...")
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    print(f"Running UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=42,
        verbose=True,
    )
    coords = reducer.fit_transform(embeddings_scaled)
    np.save(str(COORDS_PATH), coords.astype(np.float32))
    print(f"UMAP done. Coords shape: {coords.shape}")

    # Normalize coords to [0, 1] for the UI
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_norm = (coords[:, 0] - x_min) / (x_max - x_min)
    y_norm = (coords[:, 1] - y_min) / (y_max - y_min)

    print("Building points.json...")
    points = []
    for i, gid in enumerate(grain_ids):
        gid = str(gid)
        if gid not in meta.index:
            continue
        row = meta.loc[gid]
        points.append({
            "id": gid,
            "x": round(float(x_norm[i]), 5),
            "y": round(float(y_norm[i]), 5),
            "species": row["species"],
            "cn": row.get("common_name", ""),
            "dur": int(row["duration_ms"]),
        })

    with open(POINTS_PATH, "w") as f:
        json.dump(points, f, separators=(",", ":"))

    print(f"Exported {len(points)} points → {POINTS_PATH}")
    return coords


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsample", type=int, default=None,
                        help="Subsample N grains for faster UMAP (default: use all)")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    args = parser.parse_args()
    run(n_neighbors=args.n_neighbors, min_dist=args.min_dist, subsample=args.subsample)
