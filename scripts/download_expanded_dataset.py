"""
Expanded Wildlife Dataset Downloader
Downloads 50 images per animal from iNaturalist for ~150 species.
Stores into Wildlife_Demo_Dataset with resume support.

Usage:
    python scripts/download_expanded_dataset.py                     # All species
    python scripts/download_expanded_dataset.py --species Tiger      # Single species
    python scripts/download_expanded_dataset.py --limit 100          # Override per-species
    python scripts/download_expanded_dataset.py --list-species       # Show all species
"""

import argparse
import json
import os
import sys
import time
import hashlib
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from urllib.parse import urlencode

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "Wildlife_Demo_Dataset"

API_BASE = "https://api.inaturalist.org/v1"
HEADERS = {
    "User-Agent": "WildlifeCV-Research/2.0 (academic-project)",
    "Accept": "application/json",
}

IMAGES_PER_ANIMAL = 50
MIN_RESOLUTION = 400       # Minimum width or height in pixels
MIN_FILE_SIZE = 5000       # Minimum file size in bytes (skip tiny/corrupt files)
RATE_LIMIT = 1.0           # Seconds between API calls

# ---------------------------------------------------------------------------
# Complete species list with scientific names for accurate iNaturalist search
# ~150 species total, organized by category
# ---------------------------------------------------------------------------

SPECIES_TAXA = {
    # ═══════════════════════════════════════════════
    # BIG CATS
    # ═══════════════════════════════════════════════
    "Tiger":            "Panthera tigris",
    "Lion":             "Panthera leo",
    "Leopard":          "Panthera pardus",
    "Cheetah":          "Acinonyx jubatus",
    "Jaguar":           "Panthera onca",
    "SnowLeopard":      "Panthera uncia",
    "CloudedLeopard":   "Neofelis nebulosa",

    # ═══════════════════════════════════════════════
    # OTHER CATS
    # ═══════════════════════════════════════════════
    "Lynx":             "Lynx",
    "Bobcat":           "Lynx rufus",
    "Caracal":          "Caracal caracal",
    "Serval":           "Leptailurus serval",
    "Ocelot":           "Leopardus pardalis",
    "Puma":             "Puma concolor",

    # ═══════════════════════════════════════════════
    # DOG FAMILY
    # ═══════════════════════════════════════════════
    "Wolf":             "Canis lupus",
    "Fox":              "Vulpes vulpes",
    "ArcticFox":        "Vulpes lagopus",
    "FennecFox":        "Vulpes zerda",
    "Coyote":           "Canis latrans",
    "Jackal":           "Canis aureus",
    "Dhole":            "Cuon alpinus",
    "AfricanWildDog":   "Lycaon pictus",

    # ═══════════════════════════════════════════════
    # BEARS
    # ═══════════════════════════════════════════════
    "BrownBear":        "Ursus arctos",
    "BlackBear":        "Ursus americanus",
    "PolarBear":        "Ursus maritimus",
    "SunBear":          "Helarctos malayanus",
    "SlothBear":        "Melursus ursinus",
    "Panda":            "Ailuropoda melanoleuca",

    # ═══════════════════════════════════════════════
    # HOOVED ANIMALS
    # ═══════════════════════════════════════════════
    "Deer":             "Cervidae",
    "Moose":            "Alces alces",
    "Elk":              "Cervus canadensis",
    "Reindeer":         "Rangifer tarandus",
    "Antelope":         "Antilocapra americana",
    "Gazelle":          "Gazella",
    "Bison":            "Bison",
    "Buffalo":          "Syncerus caffer",
    "Yak":              "Bos grunniens",
    "Cow":              "Bos taurus",
    "Goat":             "Capra aegagrus hircus",
    "Sheep":            "Ovis aries",
    "Horse":            "Equus caballus",
    "Donkey":           "Equus asinus",
    "Zebra":            "Equus quagga",
    "Camel":            "Camelus",
    "Llama":            "Lama glama",
    "Alpaca":           "Vicugna pacos",

    # ═══════════════════════════════════════════════
    # AFRICAN ANIMALS
    # ═══════════════════════════════════════════════
    "Giraffe":          "Giraffa",
    "Elephant":         "Elephas maximus",
    "Rhino":            "Rhinocerotidae",
    "Hippopotamus":     "Hippopotamus amphibius",
    "Warthog":          "Phacochoerus africanus",

    # ═══════════════════════════════════════════════
    # MONKEYS & APES
    # ═══════════════════════════════════════════════
    "Monkey":           "Cercopithecidae",
    "Chimpanzee":       "Pan troglodytes",
    "Gorilla":          "Gorilla",
    "Orangutan":        "Pongo",
    "Baboon":           "Papio",
    "Mandrill":         "Mandrillus sphinx",
    "Gibbon":           "Hylobatidae",
    "Lemur":            "Lemuridae",

    # ═══════════════════════════════════════════════
    # AUSTRALIAN
    # ═══════════════════════════════════════════════
    "Kangaroo":         "Macropus",
    "Wallaby":          "Notamacropus",
    "Koala":            "Phascolarctos cinereus",
    "Wombat":           "Vombatidae",
    "TasmanianDevil":   "Sarcophilus harrisii",

    # ═══════════════════════════════════════════════
    # SMALL MAMMALS
    # ═══════════════════════════════════════════════
    "Otter":            "Lutrinae",
    "Badger":           "Meles meles",
    "Weasel":           "Mustela",
    "Ferret":           "Mustela putorius furo",
    "Marten":           "Martes",
    "Mongoose":         "Herpestidae",
    "Meerkat":          "Suricata suricatta",
    "Raccoon":          "Procyon lotor",
    "Skunk":            "Mephitidae",

    # ═══════════════════════════════════════════════
    # SPECIAL MAMMALS
    # ═══════════════════════════════════════════════
    "Sloth":            "Folivora",
    "Armadillo":        "Dasypodidae",
    "Anteater":         "Myrmecophagidae",
    "Pangolin":         "Pholidota",
    "Hedgehog":         "Erinaceinae",

    # ═══════════════════════════════════════════════
    # LARGE BIRDS
    # ═══════════════════════════════════════════════
    "Eagle":            "Aquila",
    "GoldenEagle":      "Aquila chrysaetos",
    "BaldEagle":        "Haliaeetus leucocephalus",
    "Owl":              "Strigiformes",
    "BarnOwl":          "Tyto alba",
    "Falcon":           "Falco",
    "Hawk":             "Accipitridae",
    "Vulture":          "Cathartidae",

    # ═══════════════════════════════════════════════
    # COLORFUL BIRDS
    # ═══════════════════════════════════════════════
    "Peacock":          "Pavo cristatus",
    "Parrot":           "Psittaciformes",
    "Macaw":            "Ara",
    "Cockatoo":         "Cacatuidae",
    "Toucan":           "Ramphastidae",

    # ═══════════════════════════════════════════════
    # COMMON BIRDS
    # ═══════════════════════════════════════════════
    "Duck":             "Anatinae",
    "Goose":            "Anser",
    "Swan":             "Cygnus",
    "Turkey":           "Meleagris gallopavo",
    "Chicken":          "Gallus gallus domesticus",
    "Pigeon":           "Columba livia",
    "Crow":             "Corvus",
    "Raven":            "Corvus corax",
    "Sparrow":          "Passeridae",

    # ═══════════════════════════════════════════════
    # FLIGHTLESS BIRDS
    # ═══════════════════════════════════════════════
    "Penguin":          "Spheniscidae",
    "Ostrich":          "Struthio camelus",
    "Emu":              "Dromaius novaehollandiae",
    "Cassowary":        "Casuarius",
    "Kiwi":             "Apteryx",

    # ═══════════════════════════════════════════════
    # SNAKES
    # ═══════════════════════════════════════════════
    "Snake":            "Serpentes",
    "Cobra":            "Naja",
    "Python":           "Pythonidae",
    "Anaconda":         "Eunectes",
    "Viper":            "Viperidae",
    "Boa":              "Boidae",

    # ═══════════════════════════════════════════════
    # LIZARDS
    # ═══════════════════════════════════════════════
    "Lizard":           "Lacertilia",
    "Iguana":           "Iguana",
    "Gecko":            "Gekkonidae",
    "MonitorLizard":    "Varanus",
    "KomodoDragon":     "Varanus komodoensis",

    # ═══════════════════════════════════════════════
    # CROCODILIANS
    # ═══════════════════════════════════════════════
    "Crocodile":        "Crocodylidae",
    "Alligator":        "Alligatoridae",
    "Caiman":           "Caimaninae",
    "Gharial":          "Gavialis gangeticus",

    # ═══════════════════════════════════════════════
    # TURTLES
    # ═══════════════════════════════════════════════
    "Tortoise":         "Testudinidae",
    "Turtle":           "Testudines",
    "SeaTurtle":        "Cheloniidae",

    # ═══════════════════════════════════════════════
    # AMPHIBIANS
    # ═══════════════════════════════════════════════
    "Frog":             "Anura",
    "Toad":             "Bufonidae",
    "Salamander":       "Urodela",
    "Newt":             "Pleurodelinae",

    # ═══════════════════════════════════════════════
    # MARINE MAMMALS / SHARKS
    # ═══════════════════════════════════════════════
    "Shark":            "Selachimorpha",
    "GreatWhiteShark":  "Carcharodon carcharias",
    "HammerheadShark":  "Sphyrnidae",
    "Dolphin":          "Delphinidae",
    "Orca":             "Orcinus orca",
    "Whale":            "Cetacea",
    "BlueWhale":        "Balaenoptera musculus",
    "Seal":             "Phocidae",
    "SeaLion":          "Otariidae",
    "Walrus":           "Odobenus rosmarus",

    # ═══════════════════════════════════════════════
    # SEA CREATURES
    # ═══════════════════════════════════════════════
    "Octopus":          "Octopoda",
    "Squid":            "Teuthida",
    "Jellyfish":        "Scyphozoa",
    "Starfish":         "Asteroidea",
    "Seahorse":         "Hippocampus",

    # ═══════════════════════════════════════════════
    # INSECTS
    # ═══════════════════════════════════════════════
    "Butterfly":        "Lepidoptera",
    "Moth":             "Heterocera",
    "Beetle":           "Coleoptera",
    "Dragonfly":        "Odonata",
    "Ant":              "Formicidae",
    "Bee":              "Anthophila",
}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_request(endpoint, params=None, max_retries=3, timeout=30):
    """Make a rate-limited request to the iNaturalist API."""
    url = f"{API_BASE}/{endpoint}"
    if params:
        url = f"{url}?{urlencode(params)}"

    for attempt in range(max_retries):
        try:
            req = Request(url, headers=HEADERS)
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except (URLError, HTTPError) as e:
            if hasattr(e, 'code') and e.code == 429:
                wait = 10 * (attempt + 1)
                print(f"    ⏳ Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"    ⚠ API error (attempt {attempt+1}): {e}")
                time.sleep(3 * (attempt + 1))
        except Exception as e:
            print(f"    ⚠ Unexpected error: {e}")
            time.sleep(2)
    return None


def search_taxon(taxon_name):
    """Search for a taxon ID by name."""
    data = api_request("taxa", {"q": taxon_name, "per_page": 1})
    if data and data.get("results"):
        return data["results"][0]["id"]
    return None


def fetch_observations(taxon_id, page=1, per_page=100):
    """Fetch research-grade observations with photos."""
    params = {
        "taxon_id": taxon_id,
        "quality_grade": "research",
        "photos": "true",
        "per_page": per_page,
        "page": page,
        "order": "desc",
        "order_by": "votes",
    }
    return api_request("observations", params)


# ---------------------------------------------------------------------------
# Download & validation
# ---------------------------------------------------------------------------

def download_image(url, filepath, timeout=30):
    """Download an image file."""
    try:
        req = Request(url, headers=HEADERS)
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read()

        if len(data) < MIN_FILE_SIZE:
            return False

        with open(filepath, "wb") as f:
            f.write(data)
        return True
    except Exception:
        return False


def validate_image(filepath):
    """Check image quality: resolution, readability."""
    if not HAS_CV2:
        # Without OpenCV, just check file size
        return os.path.getsize(str(filepath)) >= MIN_FILE_SIZE

    try:
        img = cv2.imread(str(filepath))
        if img is None:
            return False
        h, w = img.shape[:2]
        if min(h, w) < MIN_RESOLUTION:
            return False
        return True
    except Exception:
        return False


def get_photo_url(photo, size="large"):
    """Get best quality image URL from iNaturalist photo."""
    url = photo.get("url", "")
    if not url:
        return None
    return url.replace("square", size)


# ---------------------------------------------------------------------------
# Main collection logic
# ---------------------------------------------------------------------------

def collect_species(species_name, taxon_query, output_dir, limit=IMAGES_PER_ANIMAL):
    """Download images for a single species with resume support."""
    species_dir = output_dir / species_name
    species_dir.mkdir(parents=True, exist_ok=True)

    # Count existing images
    existing = list(species_dir.glob("*.jpg")) + list(species_dir.glob("*.png"))
    if len(existing) >= limit:
        print(f"  ✓ {species_name}: already has {len(existing)} images (target: {limit})")
        return len(existing)

    needed = limit - len(existing)
    print(f"  → {species_name}: need {needed} more images (have {len(existing)})")

    # Find taxon ID
    taxon_id = search_taxon(taxon_query)
    if not taxon_id:
        print(f"    ✗ Could not find taxon for '{taxon_query}'")
        return len(existing)

    time.sleep(RATE_LIMIT)

    downloaded = 0
    page = 1
    seen_urls = set()

    while downloaded < needed:
        data = fetch_observations(taxon_id, page=page, per_page=100)
        if not data or not data.get("results"):
            break

        if not data["results"]:
            break

        for obs in data["results"]:
            if downloaded >= needed:
                break

            photos = obs.get("photos", [])
            if not photos:
                continue

            # Take up to 2 photos from each observation
            for photo in photos[:2]:
                if downloaded >= needed:
                    break

                photo_url = get_photo_url(photo, "large")
                if not photo_url or photo_url in seen_urls:
                    continue
                seen_urls.add(photo_url)

                # Generate unique filename using observation + photo id
                obs_id = obs.get("id", "unknown")
                photo_id = photo.get("id", hashlib.md5(photo_url.encode()).hexdigest()[:8])
                filename = f"{species_name.lower()}_{obs_id}_{photo_id}.jpg"
                filepath = species_dir / filename

                if filepath.exists():
                    continue

                # Download
                if not download_image(photo_url, filepath):
                    continue

                # Validate
                if not validate_image(filepath):
                    filepath.unlink(missing_ok=True)
                    continue

                downloaded += 1
                total = len(existing) + downloaded
                bar_len = 25
                pct = min(total / limit, 1.0)
                filled = int(bar_len * pct)
                bar = "█" * filled + "░" * (bar_len - filled)
                print(f"\r    [{bar}] {total}/{limit}", end="", flush=True)

                # Rate limit between downloads
                time.sleep(0.3)

        page += 1
        time.sleep(RATE_LIMIT)

        # Safety: don't query too many pages
        if page > 20:
            break

    final_count = len(list(species_dir.glob("*.jpg"))) + len(list(species_dir.glob("*.png")))
    print(f"\n  ✅ {species_name}: {final_count} images total ({downloaded} new)\n")
    return final_count


# ---------------------------------------------------------------------------
# Progress tracking (resume support)
# ---------------------------------------------------------------------------

def save_progress(progress_file, completed_species):
    """Save list of completed species for resume."""
    with open(progress_file, "w") as f:
        json.dump({"completed": list(completed_species),
                    "timestamp": datetime.now().isoformat()}, f, indent=2)


def load_progress(progress_file):
    """Load progress from file."""
    if progress_file.exists():
        with open(progress_file, "r") as f:
            data = json.load(f)
            return set(data.get("completed", []))
    return set()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Expanded Wildlife Dataset Downloader")
    parser.add_argument("--species", type=str, default=None,
                        help="Single species to download (e.g., 'Tiger')")
    parser.add_argument("--limit", type=int, default=IMAGES_PER_ANIMAL,
                        help=f"Images per species (default: {IMAGES_PER_ANIMAL})")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: Wildlife_Demo_Dataset)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start fresh, ignore previous progress")
    parser.add_argument("--list-species", action="store_true",
                        help="Print all species and exit")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else OUTPUT_DIR

    if args.list_species:
        print(f"\n{'═'*60}")
        print(f"  Available species ({len(SPECIES_TAXA)} total):")
        print(f"{'═'*60}")
        for i, (name, taxon) in enumerate(SPECIES_TAXA.items(), 1):
            print(f"  {i:3d}. {name:20s} → {taxon}")
        return

    progress_file = output_dir / ".download_progress.json"
    completed = set() if args.no_resume else load_progress(progress_file)

    print("╔══════════════════════════════════════════════════════════╗")
    print("║     Expanded Wildlife Dataset Downloader                ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Output:       {output_dir}")
    print(f"  Species:      {len(SPECIES_TAXA)}")
    print(f"  Per species:  {args.limit} images")
    print(f"  Total target: ~{len(SPECIES_TAXA) * args.limit} images")
    if completed:
        print(f"  Resuming:     {len(completed)} species already done")
    print()

    if args.species:
        # Single species mode
        match = None
        if args.species in SPECIES_TAXA:
            match = args.species
        else:
            # Try case-insensitive match
            for name in SPECIES_TAXA:
                if name.lower() == args.species.lower():
                    match = name
                    break
        if match:
            collect_species(match, SPECIES_TAXA[match], output_dir, args.limit)
        else:
            print(f"  ✗ Unknown species: '{args.species}'")
            print(f"  Use --list-species to see all available species")
    else:
        # All species
        total = 0
        start_time = time.time()

        for idx, (species_name, taxon_name) in enumerate(SPECIES_TAXA.items(), 1):
            if species_name in completed:
                print(f"[{idx}/{len(SPECIES_TAXA)}] ✓ {species_name}: skipped (already complete)")
                continue

            print(f"\n[{idx}/{len(SPECIES_TAXA)}] Downloading {species_name}...")
            count = collect_species(species_name, taxon_name, output_dir, args.limit)
            total += count

            # Mark as complete if we got enough images
            if count >= args.limit:
                completed.add(species_name)
                save_progress(progress_file, completed)

        elapsed = time.time() - start_time
        minutes = elapsed / 60

        print(f"\n{'═'*60}")
        print(f"  DOWNLOAD COMPLETE")
        print(f"{'═'*60}")
        print(f"  Total species:    {len(SPECIES_TAXA)}")
        print(f"  Completed:        {len(completed)}")
        print(f"  Time elapsed:     {minutes:.1f} minutes")
        print(f"  Output directory: {output_dir}")
        print(f"{'═'*60}")


if __name__ == "__main__":
    main()
