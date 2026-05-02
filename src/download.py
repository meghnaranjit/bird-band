"""
Download bird recordings from Xeno-canto API v3.
Filters to A/B quality, single foreground bird recordings.

Requires a free API key from https://xeno-canto.org/explore/api
Set it as: export XC_API_KEY=your_key_here
"""

import os
import time
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

XENO_API = "https://xeno-canto.org/api/3/recordings"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
META_PATH = Path(__file__).parent.parent / "data" / "download_meta.csv"


def _parse_duration(length: str) -> float:
    """Convert '1:54' or '114' to seconds as float."""
    try:
        if ":" in str(length):
            parts = str(length).split(":")
            return int(parts[0]) * 60 + float(parts[1])
        return float(length or 0)
    except Exception:
        return 0.0


def get_api_key() -> str:
    key = os.environ.get("XC_API_KEY", "")
    if not key:
        raise RuntimeError(
            "Xeno-canto API key required.\n"
            "Register at https://xeno-canto.org and set:\n"
            "  export XC_API_KEY=your_key_here"
        )
    return key


def search_species(species_name: str, quality: str = "A", max_per_species: int = 10) -> list[dict]:
    """Query Xeno-canto for recordings of a species. Returns list of recording dicts."""
    parts = species_name.strip().split()
    genus, epithet = parts[0], parts[1] if len(parts) > 1 else parts[0]
    params = {
        "query": f"gen:{genus} sp:{epithet} q:{quality} type:song",
        "page": 1,
        "key": get_api_key(),
    }
    try:
        r = requests.get(XENO_API, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        recordings = data.get("recordings", [])
        return recordings[:max_per_species]
    except Exception as e:
        print(f"  [warn] {species_name}: {e}")
        return []


def download_recording(rec: dict, dest_dir: Path) -> Path | None:
    """Download a single recording. Returns local path or None on failure."""
    rec_id = rec["id"]
    # Xeno-canto provides a file URL
    file_url = rec.get("file", "")
    if not file_url:
        return None

    # Ensure URL has scheme
    if file_url.startswith("//"):
        file_url = "https:" + file_url

    ext = ".mp3"
    dest = dest_dir / f"{rec_id}{ext}"
    if dest.exists():
        return dest

    try:
        r = requests.get(file_url, timeout=30, stream=True)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return dest
    except Exception as e:
        print(f"  [warn] download failed {rec_id}: {e}")
        return None


def run(species_list: list[str], quality_filters: list[str] = ("A", "B"),
        max_per_species: int = 15) -> pd.DataFrame:
    """
    Download recordings for a list of species.
    Returns metadata DataFrame.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for species in tqdm(species_list, desc="Species"):
        species_dir = RAW_DIR / species.replace(" ", "_")
        species_dir.mkdir(exist_ok=True)

        recs = []
        for q in quality_filters:
            recs += search_species(species, quality=q, max_per_species=max_per_species)
            if len(recs) >= max_per_species:
                break

        recs = recs[:max_per_species]
        for rec in recs:
            local_path = download_recording(rec, species_dir)
            if local_path:
                rows.append({
                    "xc_id": rec["id"],
                    "species": species,
                    "common_name": rec.get("en", ""),
                    "quality": rec.get("q", ""),
                    "duration_s": _parse_duration(rec.get("length", "0")),
                    "local_path": str(local_path),
                })

        time.sleep(0.2)  # be polite to the API

    meta = pd.DataFrame(rows)
    meta.to_csv(META_PATH, index=False)
    print(f"\nDownloaded {len(meta)} recordings → {META_PATH}")
    return meta


DEFAULT_SPECIES = [
    # ── Thrushes — flute-like, ideal for melodic/tonal matching ───────────────
    "Turdus migratorius",       # American Robin
    "Hylocichla mustelina",     # Wood Thrush
    "Catharus ustulatus",       # Swainson's Thrush
    "Catharus guttatus",        # Hermit Thrush
    "Catharus fuscescens",      # Veery
    "Catharus minimus",         # Gray-cheeked Thrush
    "Turdus merula",            # Eurasian Blackbird
    "Turdus philomelos",        # Song Thrush
    "Turdus viscivorus",        # Mistle Thrush
    "Luscinia megarhynchos",    # Common Nightingale — legendary complexity
    "Erithacus rubecula",       # European Robin
    "Luscinia svecica",         # Bluethroat

    # ── Warblers (New World) — trills, buzzes, whistle phrases ───────────────
    "Setophaga ruticilla",      # American Redstart
    "Setophaga petechia",       # Yellow Warbler
    "Setophaga caerulescens",   # Black-throated Blue Warbler
    "Setophaga magnolia",       # Magnolia Warbler
    "Setophaga pensylvanica",   # Chestnut-sided Warbler
    "Setophaga citrina",        # Hooded Warbler
    "Cardellina canadensis",    # Canada Warbler
    "Protonotaria citrea",      # Prothonotary Warbler
    "Vermivora chrysoptera",    # Golden-winged Warbler
    "Geothlypis trichas",       # Common Yellowthroat
    "Mniotilta varia",          # Black-and-white Warbler
    "Icteria virens",           # Yellow-breasted Chat
    "Oporornis agilis",         # Connecticut Warbler

    # ── Old World warblers — varied textures ──────────────────────────────────
    "Sylvia atricapilla",       # Eurasian Blackcap
    "Phylloscopus trochilus",   # Willow Warbler
    "Phylloscopus collybita",   # Common Chiffchaff
    "Acrocephalus scirpaceus",  # Reed Warbler

    # ── Tanagers / Cardinals / Grosbeaks — rich melodic songs ────────────────
    "Cardinalis cardinalis",    # Northern Cardinal
    "Piranga olivacea",         # Scarlet Tanager
    "Piranga rubra",            # Summer Tanager
    "Pheucticus ludovicianus",  # Rose-breasted Grosbeak
    "Pheucticus melanocephalus",# Black-headed Grosbeak
    "Passerina cyanea",         # Indigo Bunting
    "Passerina ciris",          # Painted Bunting

    # ── Finches — canary-like, buzzy, bright ─────────────────────────────────
    "Spinus tristis",           # American Goldfinch
    "Haemorhous purpureus",     # Purple Finch
    "Haemorhous mexicanus",     # House Finch
    "Spinus pinus",             # Pine Siskin
    "Fringilla coelebs",        # Common Chaffinch
    "Carduelis carduelis",      # European Goldfinch
    "Serinus serinus",          # European Serin
    "Chloris chloris",          # European Greenfinch

    # ── Sparrows — chip/trill variety ─────────────────────────────────────────
    "Melospiza melodia",        # Song Sparrow
    "Zonotrichia albicollis",   # White-throated Sparrow
    "Spizella passerina",       # Chipping Sparrow
    "Spizella pusilla",         # Field Sparrow
    "Passerculus sandwichensis",# Savannah Sparrow
    "Melospiza lincolnii",      # Lincoln's Sparrow
    "Pooecetes gramineus",      # Vesper Sparrow

    # ── Wrens — complex, bubbling, rapid ──────────────────────────────────────
    "Troglodytes aedon",        # House Wren
    "Troglodytes troglodytes",  # Winter Wren — incredibly rapid/complex
    "Cistothorus palustris",    # Marsh Wren
    "Thryothorus ludovicianus", # Carolina Wren
    "Campylorhynchus brunneicapillus", # Cactus Wren

    # ── Mimidae — extreme complexity, long phrases ────────────────────────────
    "Mimus polyglottos",        # Northern Mockingbird
    "Toxostoma rufum",          # Brown Thrasher
    "Dumetella carolinensis",   # Gray Catbird

    # ── Vireos — rich, repeated phrases ──────────────────────────────────────
    "Vireo olivaceus",          # Red-eyed Vireo
    "Vireo gilvus",             # Warbling Vireo
    "Vireo flavifrons",         # Yellow-throated Vireo
    "Vireo solitarius",         # Blue-headed Vireo

    # ── Blackbirds / Meadowlarks / Orioles ────────────────────────────────────
    "Icterus galbula",          # Baltimore Oriole — pure whistles
    "Sturnella magna",          # Eastern Meadowlark — flute-like
    "Sturnella neglecta",       # Western Meadowlark
    "Dolichonyx oryzivorus",    # Bobolink — bubbly, complex
    "Oriolus oriolus",          # Eurasian Golden Oriole — liquid flute

    # ── Flycatchers / Kingbirds ───────────────────────────────────────────────
    "Contopus virens",          # Eastern Wood-Pewee
    "Myiarchus crinitus",       # Great Crested Flycatcher
    "Pitangus sulphuratus",     # Great Kiskadee

    # ── Nuthatches / Creepers / Tits ─────────────────────────────────────────
    "Sitta carolinensis",       # White-breasted Nuthatch
    "Sitta europaea",           # Eurasian Nuthatch
    "Poecile atricapillus",     # Black-capped Chickadee
    "Baeolophus bicolor",       # Tufted Titmouse
    "Parus major",              # Great Tit
    "Cyanistes caeruleus",      # Blue Tit
    "Regulus calendula",        # Ruby-crowned Kinglet — surprisingly rich

    # ── Larks / Pipits — sustained aerial song ────────────────────────────────
    "Alauda arvensis",          # Eurasian Skylark — extraordinary sustained song
    "Anthus trivialis",         # Tree Pipit

    # ── Corvids — rattles, gurgles, caws, clicks ─────────────────────────────
    "Corvus brachyrhynchos",    # American Crow
    "Corvus corax",             # Common Raven — rich varied vocalizations
    "Corvus corone",            # Carrion Crow
    "Corvus monedula",          # Western Jackdaw
    "Cyanocitta cristata",      # Blue Jay — harsh, varied
    "Garrulus glandarius",      # Eurasian Jay
    "Pica pica",                # Eurasian Magpie
    "Perisoreus canadensis",    # Gray Jay

    # ── Woodpeckers — drums, rattles, calls ───────────────────────────────────
    "Dryocopus pileatus",       # Pileated Woodpecker — wild laugh/rattle
    "Melanerpes carolinus",     # Red-bellied Woodpecker
    "Colaptes auratus",         # Northern Flicker
    "Dryobates pubescens",      # Downy Woodpecker
    "Dendrocopos major",        # Great Spotted Woodpecker (European)
    "Picus viridis",            # European Green Woodpecker — laughing call

    # ── Herons / large waders ─────────────────────────────────────────────────
    "Ardea herodias",           # Great Blue Heron — deep croaks
    "Ardea cinerea",            # Grey Heron

    # ── Other ─────────────────────────────────────────────────────────────────
    "Pipilo erythrophthalmus",  # Eastern Towhee
    "Sialia sialis",            # Eastern Bluebird
    "Certhia americana",        # Brown Creeper
]


if __name__ == "__main__":
    meta = run(DEFAULT_SPECIES, max_per_species=15)
    print(meta.head())
