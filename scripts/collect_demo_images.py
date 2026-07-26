"""
Wildlife Demo Image Collector
Downloads high-quality wildlife images from iNaturalist API into the
Wildlife_Demo_Dataset folder structure for demonstration and testing.

Downloads 10-20 images per species with resolution validation.

Usage:
    python scripts/collect_demo_images.py                    # All species
    python scripts/collect_demo_images.py --species tiger     # Single species
    python scripts/collect_demo_images.py --limit 5           # Limit per species
"""

import argparse
import os
import sys
import time
import json
import hashlib
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from urllib.parse import urlencode

import cv2
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEMO_DATASET_DIR = project_root / "Wildlife_Demo_Dataset"

API_BASE = "https://api.inaturalist.org/v1"
HEADERS = {
    "User-Agent": "WildlifeCV-Research/2.0 (academic-project)",
    "Accept": "application/json",
}

# Species → iNaturalist taxon search name (54 species)
SPECIES_TAXA = {
    # ── Big Cats ──
    "Tiger":        "Panthera tigris",
    "Lion":         "Panthera leo",
    "Leopard":      "Panthera pardus",
    "Cheetah":      "Acinonyx jubatus",
    "Jaguar":       "Panthera onca",
    "SnowLeopard":  "Panthera uncia",
    "Cougar":       "Puma concolor",
    # ── Bears ──
    "Bear":         "Ursidae",
    "PolarBear":    "Ursus maritimus",
    "Panda":        "Ailuropoda melanoleuca",
    "GrizzlyBear":  "Ursus arctos horribilis",
    # ── Canines ──
    "Wolf":         "Canis lupus",
    "Fox":          "Vulpes vulpes",
    "Coyote":       "Canis latrans",
    "Jackal":       "Canis aureus",
    "AfricanWildDog": "Lycaon pictus",
    # ── Large Mammals ──
    "Elephant":     "Elephas maximus",
    "Rhinoceros":   "Rhinocerotidae",
    "Hippopotamus":  "Hippopotamus amphibius",
    "Giraffe":      "Giraffa",
    "Zebra":        "Equus quagga",
    "Buffalo":      "Syncerus caffer",
    "Bison":        "Bison",
    "Camel":        "Camelus",
    # ── Deer & Antelope ──
    "Deer":         "Cervidae",
    "Moose":        "Alces alces",
    "Elk":          "Cervus canadensis",
    "Antelope":     "Antilocapra americana",
    # ── Primates ──
    "Monkey":       "Cercopithecidae",
    "Gorilla":      "Gorilla",
    "Chimpanzee":   "Pan troglodytes",
    "Orangutan":    "Pongo",
    "Baboon":       "Papio",
    # ── Other Mammals ──
    "WildBoar":     "Sus scrofa",
    "Dog":          "Canis lupus familiaris",
    "Horse":        "Equus caballus",
    "Kangaroo":     "Macropus",
    "Koala":        "Phascolarctos cinereus",
    "Sloth":        "Folivora",
    # ── Birds ──
    "Peacock":      "Pavo cristatus",
    "Eagle":        "Aquila",
    "Owl":          "Strigiformes",
    "Hawk":         "Accipitridae",
    "Falcon":       "Falco",
    "Parrot":       "Psittaciformes",
    "Flamingo":     "Phoenicopteridae",
    "Penguin":      "Spheniscidae",
    "Ostrich":      "Struthio camelus",
    # ── Reptiles ──
    "Snake":        "Serpentes",
    "Crocodile":    "Crocodylidae",
    "Lizard":       "Lacertilia",
    "Turtle":       "Testudines",
    "KomodoDragon": "Varanus komodoensis",
    # ── Marine ──
    "Dolphin":      "Delphinidae",
}

MIN_RESOLUTION = 480   # Minimum width or height in pixels (relaxed for demo)
DEFAULT_LIMIT = 15     # Images per species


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


def fetch_observations(taxon_id, page=1, per_page=50):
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
        with open(filepath, "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print(f"    ⚠ Download failed: {e}")
        return False


def validate_image(filepath, min_res=MIN_RESOLUTION):
    """Check image quality: resolution, readability, sharpness."""
    try:
        img = cv2.imread(str(filepath))
        if img is None:
            return False, "Corrupted/unreadable"

        h, w = img.shape[:2]
        if min(h, w) < min_res:
            return False, f"Too small ({w}×{h})"

        # Sharpness check (Laplacian variance)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap_var < 30:
            return False, f"Blurry (variance={lap_var:.1f})"

        return True, f"OK ({w}×{h}, sharpness={lap_var:.0f})"
    except Exception as e:
        return False, str(e)


def get_photo_url(photo, size="large"):
    """Get best quality image URL from iNaturalist photo."""
    url = photo.get("url", "")
    if not url:
        return None
    return url.replace("square", size)


# ---------------------------------------------------------------------------
# Main collection logic
# ---------------------------------------------------------------------------

def collect_species(species_name, taxon_query, output_dir, limit=DEFAULT_LIMIT):
    """Download demo images for a single species."""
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

    downloaded = 0
    page = 1

    while downloaded < needed:
        data = fetch_observations(taxon_id, page=page, per_page=50)
        if not data or not data.get("results"):
            break

        for obs in data["results"]:
            if downloaded >= needed:
                break

            photos = obs.get("photos", [])
            if not photos:
                continue

            photo_url = get_photo_url(photos[0], "large")
            if not photo_url:
                continue

            # Generate unique filename
            obs_id = obs.get("id", "unknown")
            filename = f"{species_name.lower()}_{obs_id}.jpg"
            filepath = species_dir / filename

            if filepath.exists():
                continue

            # Download
            if not download_image(photo_url, filepath):
                continue

            # Validate
            valid, msg = validate_image(filepath)
            if not valid:
                filepath.unlink(missing_ok=True)
                continue

            downloaded += 1
            total = len(existing) + downloaded
            print(f"    [{total}/{limit}] {filename} — {msg}")

            # Rate limit
            time.sleep(1.1)

        page += 1
        if page > 10:
            break

    final_count = len(list(species_dir.glob("*.jpg"))) + len(list(species_dir.glob("*.png")))
    print(f"  ✓ {species_name}: {final_count} images total\n")
    return final_count


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Wildlife Demo Image Collector")
    parser.add_argument("--species", type=str, default=None,
                        help="Single species to download (e.g., 'Tiger')")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                        help=f"Images per species (default: {DEFAULT_LIMIT})")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: Wildlife_Demo_Dataset)")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else DEMO_DATASET_DIR

    print("╔══════════════════════════════════════════════════════════╗")
    print("║       Wildlife Demo Image Collector                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Output:     {output_dir}")
    print(f"  Per species: {args.limit} images")
    print(f"  Min resolution: {MIN_RESOLUTION}p")
    print()

    if args.species:
        # Single species
        if args.species in SPECIES_TAXA:
            collect_species(args.species, SPECIES_TAXA[args.species],
                            output_dir, args.limit)
        else:
            print(f"  ✗ Unknown species: '{args.species}'")
            print(f"  Available: {', '.join(SPECIES_TAXA.keys())}")
    else:
        # All species
        total = 0
        for species, taxon in SPECIES_TAXA.items():
            count = collect_species(species, taxon, output_dir, args.limit)
            total += count

        print(f"{'═'*60}")
        print(f"  COMPLETE — {total} total images across {len(SPECIES_TAXA)} species")
        print(f"{'═'*60}")


if __name__ == "__main__":
    main()
