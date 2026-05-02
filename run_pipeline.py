"""
Run the full pipeline end-to-end.

Usage:
  python run_pipeline.py                         # download + segment + embed + index
  python run_pipeline.py --step visualize        # UMAP + export points.json
  python run_pipeline.py --step serve            # start the explorer UI at localhost:8000
  python run_pipeline.py --mosaic song.mp3       # mosaic an input file
  python run_pipeline.py --compare orig.mp3 bird.wav  # compare original vs mosaic
"""

import argparse
import json
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

UI_DIR = Path(__file__).parent / "ui"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step",
                        choices=["download", "segment", "embed", "index",
                                 "visualize", "serve", "all"],
                        default=None)
    parser.add_argument("--mosaic", metavar="INPUT_AUDIO",
                        help="After pipeline, mosaic this file")
    parser.add_argument("--output", default="output_mosaic.wav",
                        help="Output path for mosaic (default: output_mosaic.wav)")
    parser.add_argument("--species-count", type=int, default=100,
                        help="Number of species to download (default: 100)")
    parser.add_argument("--recordings-per-species", type=int, default=15)
    parser.add_argument("--compare", nargs=2, metavar=("ORIG", "BIRD"),
                        help="Launch waveform comparison: --compare original.mp3 bird.wav")
    args = parser.parse_args()

    step = args.step or "all" if not (args.mosaic or args.compare) else args.step

    if step in ("download", "all"):
        print("=" * 50)
        print("STEP 1: Downloading recordings")
        print("=" * 50)
        import download
        from download import DEFAULT_SPECIES
        species = DEFAULT_SPECIES[:args.species_count]
        download.run(species, max_per_species=args.recordings_per_species)

    if step in ("segment", "all"):
        print("\n" + "=" * 50)
        print("STEP 2: Segmenting into grains")
        print("=" * 50)
        import segment
        segment.run()

    if step in ("embed", "all"):
        print("\n" + "=" * 50)
        print("STEP 3: Extracting BirdNET embeddings")
        print("=" * 50)
        import embed
        embed.run()

    if step in ("index", "all"):
        print("\n" + "=" * 50)
        print("STEP 4: Building FAISS index")
        print("=" * 50)
        import build_index
        build_index.build()

    if step in ("visualize",):
        print("\n" + "=" * 50)
        print("STEP 5: UMAP projection + export")
        print("=" * 50)
        import visualize
        visualize.run()

    if step in ("serve",):
        print("\nStarting explorer at http://localhost:8000")
        import uvicorn
        uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

    if args.mosaic:
        print("\n" + "=" * 50)
        print("MOSAICING")
        print("=" * 50)
        import mosaic
        mosaic.mosaic(args.mosaic, args.output)

    if args.compare:
        import socket
        orig_path = str(Path(args.compare[0]).resolve())
        bird_path = str(Path(args.compare[1]).resolve())
        cfg = {"original": orig_path, "bird": bird_path}
        cfg_path = UI_DIR / "compare_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"\nCompare config written → {cfg_path}")
        print(f"  original : {orig_path}")
        print(f"  bird     : {bird_path}")

        def _port_in_use(port):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                return s.connect_ex(("127.0.0.1", port)) == 0

        if _port_in_use(8000):
            print("\nServer already running — opening http://localhost:8000/compare")
            webbrowser.open("http://localhost:8000/compare")
        else:
            print("\nStarting server at http://localhost:8000/compare")
            import threading
            threading.Timer(1.0, lambda: webbrowser.open("http://localhost:8000/compare")).start()
            import uvicorn
            uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
