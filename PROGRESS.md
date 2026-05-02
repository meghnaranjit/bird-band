# Bird Mosaicing — Progress

## Status: active development

---

## What's built and working

### Pipeline (`run_pipeline.py`)
Single entrypoint for all steps. Key flags:
```
--step [download|segment|embed|index|visualize|serve|all]
--mosaic INPUT --output OUT   # mosaic an audio file (standalone, no pipeline steps)
--compare ORIG BIRD           # launch waveform compare viewer
```

### Data (`--step download`)
- **Xeno-canto API v3** with `XC_API_KEY` env var
- **99 species**, 15 recordings each — **1,414 recordings** total
- Acoustic categories covered:
  - Flute-like / melodic: thrushes (Hermit, Wood, Swainson's, Veery), Nightingale, European Robin
  - Tonal whistles: orioles, grosbeaks, tanagers, finches
  - Trills / buzzy: warblers (New World + Old World), sparrows
  - Complex / mimicking: Mockingbird, Brown Thrasher, Gray Catbird
  - Rapid / bubbly: wrens (Winter Wren especially), Bobolink
  - Dark / rough: corvids (Crow, Raven, Jay, Magpie), woodpeckers (Pileated, Flicker), herons
  - Sustained aerial: Skylark
  - European / tropical diversity: Blackbird, Song Thrush, Blackcap, Chiffchaff

### Segmentation (`--step segment`)
- **Syllable segmentation** via energy-envelope thresholding (not fixed windows)
- 5ms frame step, 20ms RMS window, −38 dB threshold, 60ms gap merge
- PRE/POST 20ms margins, 150ms–1500ms grain duration
- **Denoising** applied per source recording before segmentation:
  - 4th-order Butterworth high-pass at 200 Hz (removes rumble/wind)
  - Spectral subtraction (`noisereduce`) with 0.5s noise reference, `prop_decrease=0.8`
- **~77,000 grains** currently (embedding in progress)

### Feature extraction (`--step embed`) — *currently running*
164-dimensional embedding per grain:
- **5 temporal segments × 28 dims** = 140: MFCC mean (13) + delta-MFCC mean (13) + spectral centroid (1, normalised to Nyquist) + RMS (1)
- **12 dims** global spectral shape: centroid, bandwidth, rolloff, flatness, RMS, contrast×7
- **12 dims** global chroma (chroma_stft, n_fft=512)
- Stored: `grain_embeddings.npy`, `grain_ids.npy`, `mfcc_seqs.pkl` (for DTW)
- F0 stored separately in `metadata.csv` via `librosa.yin` (not in embedding vector)

### FAISS index (`--step index`)
- StandardScaler (z-score) fitted on corpus → L2-normalised → cosine similarity via flat L2
- Scaler saved to `index/scaler.pkl` so query frames are normalised consistently

### Mosaicing engine (`src/mosaic.py`)
Per-frame pipeline:
1. **Onset-based input segmentation** — `librosa.onset_detect(backtrack=True)` replaces fixed 300ms windows. Works across rhythmic, melodic, ambient, and rubato music. Short inter-onset intervals are accumulated to ≥150ms; long segments split at the lowest-RMS point near the midpoint. Falls back to 400ms fixed windows for drones/silence.
2. **FAISS top-30** retrieval on 164-dim embedded + scaled query vector
3. **DTW re-ranking** (Sakoe-Chiba band, path-normalised distance) on delta-MFCC sequences
4. **F0 pitch matching** — only on monophonic frames (spectral flatness < 0.1, voiced fraction ≥ 40%). Prefers grains already within ±5 semitones before falling back to nearest.
5. **Pitch shift + time stretch** via Rubber Band (pyrubberband), PV fallback:
   - Hard cap: **±5 semitones** pitch, **×0.67–1.5** stretch — preserves bird call identity
   - When required shift exceeds cap, plays at slightly wrong pitch rather than distorting
6. **RMS normalisation** to target 0.08 per grain (not peak — preserves relative dynamics)
7. **80ms equal-power crossfade** between grains (cos/sin curves, not linear)

### Visualizer (`--step visualize` + `--step serve`)
- UMAP (n_neighbors=15, min_dist=0.1) on StandardScaler-normalised embeddings
- Canvas scatter, 20 species colours, hover-to-play via Web Audio API
- Scroll zoom, drag pan, click pin, species legend with mute
- Served via FastAPI at `localhost:8000`

### Waveform compare viewer (`--compare ORIG BIRD`)
- Dual waveform (original top, bird mosaic bottom)
- Min/max envelope rendered at device pixel ratio
- Single audio source, A/B toggle (orig / bird buttons)
- Shared playhead on both waveforms, click-to-seek on either
- Space = play/pause, ←→ = ±5s seek

---

## What's not working / known issues

- **Similarity still limited by corpus–query domain gap** — bird calls are sparse/tonal, music is dense/polyphonic. The chroma + brightness features in the embedding help but don't fully bridge it.
- **UMAP is stale** — built on old 10k grain run, needs a `--step visualize` after embed + index complete.
- **Denoising only on new grains** — the ~10k original grains were segmented before denoising was added. A full re-segment would clean them up.

---

## What's pending right now

- [ ] `--step embed` running (~77k grains, ~8 min remaining)
- [ ] `--step index` to rebuild FAISS after embed completes
- [ ] Re-run `--step visualize` to update UMAP to 77k grains
- [ ] Test mosaic on `violin.wav`

---

## What diverged from original DESIGN.md

| Original plan | What actually happened |
|---|---|
| BirdNET embeddings (1024-dim) | Abandoned — TFLite doesn't expose intermediate tensors. Replaced with librosa spectral features (164-dim). Actually better for timbral similarity. |
| ~100ms fixed grain clips | Syllable segmentation — variable 150ms–1500ms natural calls |
| No time-stretching | Phase vocoder (handrolled PV with peak locking) + Rubber Band for pitch shift and time stretch, capped at ±5 st / ×1.5 |
| Simple concatenation | 80ms equal-power crossfade |
| Flat FAISS, upgrade to IVF at scale | Still flat L2 at 77k — fine, no need to switch yet |
| Farthest-point diversity sampling | Not implemented — syllable segmentation + large corpus achieves diversity naturally |
| D3 scatter | Canvas-based (faster at 77k points) |
