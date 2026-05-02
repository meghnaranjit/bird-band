# Bird Audio Similarity + Resynthesis System

## Core Idea

Take any piece of music, segment it into short frames, find the perceptually closest bird chirp for each frame, and reconstruct the music entirely from bird sounds. The output is a "bird mosaicing" of the original audio.

The system is built around three things: a curated, diversity-optimized corpus of bird grains; a neural embedding space (BirdNET) that organizes those grains by acoustic character; and a nearest-neighbor retrieval engine that matches music frames to bird grains at query time.

---

## Architecture

```
Xeno-canto API
      │
      ▼
[1. Data Ingestion]
  Download recordings (A/B quality, single foreground bird)
  Start: ~200–500 species, 5–10 recordings each
      │
      ▼
[2. Segmentation]
  Onset detection → grain extraction (~100ms clips)
  librosa.onset.onset_detect
  Store as .wav files + metadata CSV
      │
      ▼
[3. Feature Extraction]
  BirdNET embeddings per grain (via birdnetlib)
  Primary representation: 1024-dim embedding vector
  Optional secondary: MFCC, spectral centroid, RMS
      │
      ▼
[4. Diversity Selection]
  Farthest-point sampling on embedding space
  Constraint: cap per-species contribution
  Target: ~10k–20k maximally diverse grains
      │
      ▼
[5. FAISS Index]
  Flat L2 index (small corpus)
  → IVF index at scale
      │
      ▼
[6. UMAP Projection]
  2D coordinates for visualization
  Color by species
      │
      ▼
[7. Interactive UI]          [8. Mosaicing Engine]
  D3 scatter plot              Input audio → segment
  Hover: play grain            Per-frame embedding
  Click: inspect neighbors     FAISS nearest-neighbor
                               Concatenate grains
                               Output: bird-rendered audio
```

---

## Key Design Decisions

### Embeddings: BirdNET for everything (initially)

BirdNET embeddings are species-discriminative, not timbre-discriminative. For mosaicing this is a feature, not a bug — the "wrong" matches are often the most musically surprising. We can swap or blend the retrieval representation later once we've heard what raw substitution sounds like.

### No time-stretching

Bird sounds have complex, often inharmonic, rapidly modulating spectra. Phase vocoders smear them badly. Instead:
- Prefer grains whose natural duration is close to the target window
- Let grain length drive rhythm loosely rather than forcing a grid
- Overlap-add without stretching

The rhythm of the output emerges from grain selection, not from forcing bird sounds into boxes.

### Output format

Offline render first. The mosaicing engine takes an input file and outputs a file. Real-time performance mode is a later concern.

---

## Build Sequence

### Phase 1 — End-to-end pipeline, small data (get something audible)
- [ ] Xeno-canto downloader (200 recordings, A/B quality filter)
- [ ] Onset detection + grain extraction
- [ ] BirdNET embeddings per grain
- [ ] FAISS flat index
- [ ] Mosaicing: segment input → nearest-neighbor → concatenate output
- [ ] **Listen to it**

### Phase 2 — Scale + diversity
- [ ] Expand to ~2000 recordings
- [ ] Farthest-point sampling → ~20k representative grains
- [ ] Switch to FAISS IVF index

### Phase 3 — Visualization
- [ ] UMAP 2D projection
- [ ] D3 scatter plot + Web Audio API playback on hover
- [ ] FastAPI backend serving grain audio + coordinates

### Phase 4 — Retrieval tuning
- [ ] Blend embeddings (BirdNET + spectral features)
- [ ] Pitch-class soft constraint on retrieval
- [ ] Crossfading between grains

---

## Stack

| Component | Library |
|-----------|---------|
| Audio I/O | `librosa`, `soundfile` |
| Segmentation | `librosa.onset` |
| Embeddings | `birdnetlib` (BirdNET wrapper) |
| Dim reduction | `umap-learn` |
| Nearest neighbor | `faiss-cpu` |
| Data | Xeno-canto REST API |
| Backend (later) | `fastapi` |
| UI (later) | D3.js + Web Audio API |

---

## Project Structure

```
birds/
├── DESIGN.md
├── requirements.txt
├── data/
│   ├── raw/           # downloaded recordings (.mp3/.wav)
│   ├── grains/        # extracted grain .wav files
│   └── metadata.csv   # grain_id, species, file, start_ms, duration_ms
├── embeddings/        # grain_embeddings.npy + grain_ids.npy
├── index/             # FAISS index file
└── src/
    ├── download.py    # Xeno-canto downloader
    ├── segment.py     # onset detection + grain extraction
    ├── embed.py       # BirdNET embeddings
    ├── build_index.py # FAISS index builder
    ├── mosaic.py      # audio mosaicing engine
    └── visualize.py   # UMAP + export for UI
```

---

## Open Questions

- **Grain overlap**: simple concatenation vs. crossfade envelope (50% overlap-add)?
- **Retrieval embedding**: pure BirdNET vs. BirdNET + spectral blend — TBD after hearing Phase 1 output
- **UI hosting**: local-only vs. deployable web app?
