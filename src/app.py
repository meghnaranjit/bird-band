"""
FastAPI server for the bird tools.

Routes:
  GET /              → bird call explorer (UMAP scatter)
  GET /points.json   → UMAP grain coordinates
  GET /grain/{id}    → stream grain .wav
  GET /compare       → waveform comparison page
  GET /audio/orig    → stream the original audio (compare mode)
  GET /audio/bird    → stream the bird mosaic  (compare mode)
"""

import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

UI_DIR     = Path(__file__).parent.parent / "ui"
INDEX_META = Path(__file__).parent.parent / "index" / "index_meta.csv"
COMPARE_CFG = UI_DIR / "compare_config.json"

app = FastAPI()


# ── explorer ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root():
    html = UI_DIR / "index.html"
    if not html.exists():
        raise HTTPException(500, "ui/index.html not found — run --step visualize first")
    return html.read_text()


@app.get("/points.json")
def points():
    p = UI_DIR / "points.json"
    if not p.exists():
        raise HTTPException(500, "points.json not found — run --step visualize first")
    return FileResponse(str(p), media_type="application/json")


@app.get("/grain/{grain_id}")
def grain(grain_id: str):
    if not all(c.isalnum() or c == "-" for c in grain_id):
        raise HTTPException(400, "Invalid grain ID")
    import pandas as pd
    meta = pd.read_csv(str(INDEX_META))
    row  = meta[meta["grain_id"] == grain_id]
    if row.empty:
        raise HTTPException(404, f"Grain {grain_id} not found")
    path = Path(row.iloc[0]["grain_path"])
    if not path.exists():
        raise HTTPException(404, f"File missing: {path}")
    return FileResponse(str(path), media_type="audio/wav")


# ── compare ──────────────────────────────────────────────────────────────────

@app.get("/compare", response_class=HTMLResponse)
def compare_page():
    html = UI_DIR / "compare.html"
    if not html.exists():
        raise HTTPException(500, "compare.html not found")
    return html.read_text()


def _compare_path(key: str) -> Path:
    if not COMPARE_CFG.exists():
        raise HTTPException(500, "No comparison loaded — run --compare orig bird")
    cfg  = json.loads(COMPARE_CFG.read_text())
    path = Path(cfg.get(key, ""))
    if not path.exists():
        raise HTTPException(404, f"Audio file not found: {path}")
    return path


@app.get("/audio/orig")
def audio_orig():
    path = _compare_path("original")
    return FileResponse(str(path), media_type="audio/mpeg" if str(path).endswith(".mp3") else "audio/wav")


@app.get("/audio/bird")
def audio_bird():
    path = _compare_path("bird")
    return FileResponse(str(path), media_type="audio/mpeg" if str(path).endswith(".mp3") else "audio/wav")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
