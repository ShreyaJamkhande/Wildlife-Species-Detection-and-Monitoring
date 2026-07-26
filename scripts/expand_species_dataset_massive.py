"""
Massive Wildlife Dataset Expansion Script

Downloads and organizes wildlife images from multiple sources to build
a large-scale training dataset (target: 300K–500K+ images).

Sources:
  • Flickr API (requires API key, set FLICKR_API_KEY env var)
  • iNaturalist observations API (rate-limited, no key needed)

Capabilities:
  • Download species images from Flickr and iNaturalist
  • Filter duplicates using content hashing
  • Remove low-resolution images (< 224px)
  • Balance class distributions
  • Organize images by species folder
  • Resume support — tracks progress in .state.json

Usage:
    python scripts/expand_species_dataset_massive.py
    python scripts/expand_species_dataset_massive.py --species "wolf,fox,deer"
    python scripts/expand_species_dataset_massive.py --per-species 1500
"""

import os
import sys
import json
import time
import hashlib
import argparse
import urllib.request
import urllib.parse
from pathlib import Path
from typing import List, Optional, Dict, Set
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classification.hierarchical_classifier import L3_CLASSES
from src.utils import get_logger

logger = get_logger("dataset_expansion")

# Target species list (from our taxonomy)
DEFAULT_SPECIES = L3_CLASSES[:250]  # Use first 250 species


# ═══════════════════════════════════════════════════════════════════════
# State Manager (resume support)
# ═══════════════════════════════════════════════════════════════════════

class DownloadState:
    """Tracks download progress for resume support."""

    def __init__(self, state_path: str):
        self.state_path = Path(state_path)
        self.downloaded: Dict[str, int] = {}
        self.seen_hashes: Set[str] = set()
        self.failed_urls: Set[str] = set()
        self._load()

    def _load(self):
        if self.state_path.exists():
            with open(self.state_path) as f:
                data = json.load(f)
            self.downloaded = data.get("downloaded", {})
            self.seen_hashes = set(data.get("seen_hashes", []))
            self.failed_urls = set(data.get("failed_urls", []))
            total = sum(self.downloaded.values())
            logger.info(f"Resumed state: {total} images across {len(self.downloaded)} species")

    def save(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "downloaded": self.downloaded,
            "seen_hashes": list(self.seen_hashes)[-50000:],  # Keep last 50K
            "failed_urls": list(self.failed_urls)[-5000:],
        }
        with open(self.state_path, "w") as f:
            json.dump(data, f)

    def get_count(self, species: str) -> int:
        return self.downloaded.get(species, 0)

    def increment(self, species: str):
        self.downloaded[species] = self.downloaded.get(species, 0) + 1


# ═══════════════════════════════════════════════════════════════════════
# Image Downloading & Validation
# ═══════════════════════════════════════════════════════════════════════

def download_image(url: str, save_path: str, timeout: int = 15) -> bool:
    """Download a single image with error handling."""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "WildlifeDatasetCollector/1.0 (research)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()

        if len(data) < 5000:  # Skip tiny files
            return False

        with open(save_path, "wb") as f:
            f.write(data)
        return True
    except Exception:
        return False


def compute_file_hash(filepath: str) -> str:
    """Compute SHA256-based content hash."""
    try:
        with open(filepath, "rb") as f:
            data = f.read(65536)
        size = os.path.getsize(filepath)
        return hashlib.sha256(data + str(size).encode()).hexdigest()[:16]
    except Exception:
        return ""


def check_resolution(filepath: str, min_res: int = 224) -> bool:
    """Verify image meets minimum resolution."""
    try:
        from PIL import Image
        with Image.open(filepath) as img:
            w, h = img.size
            return min(w, h) >= min_res
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════
# iNaturalist Downloader
# ═══════════════════════════════════════════════════════════════════════

def fetch_inaturalist_images(
    species_name: str,
    max_images: int = 500,
    quality_grade: str = "research",
) -> List[str]:
    """
    Fetch image URLs from iNaturalist API.

    Args:
        species_name: common or scientific species name
        max_images: maximum URLs to return
        quality_grade: 'research', 'needs_id', or 'any'

    Returns:
        List of image URLs
    """
    urls = []
    page = 1
    per_page = 50  # iNat API max

    search_name = species_name.replace("_", " ")

    while len(urls) < max_images and page <= 10:
        try:
            params = urllib.parse.urlencode({
                "q": search_name,
                "quality_grade": quality_grade,
                "photos": "true",
                "per_page": per_page,
                "page": page,
                "order": "desc",
                "order_by": "votes",
            })
            api_url = f"https://api.inaturalist.org/v1/observations?{params}"

            req = urllib.request.Request(
                api_url,
                headers={"User-Agent": "WildlifeResearch/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode())

            results = data.get("results", [])
            if not results:
                break

            for obs in results:
                for photo in obs.get("photos", []):
                    url = photo.get("url", "")
                    if url:
                        # Get medium-sized image
                        url = url.replace("square", "medium").replace("small", "medium")
                        urls.append(url)
                        if len(urls) >= max_images:
                            break
                if len(urls) >= max_images:
                    break

            page += 1
            time.sleep(1.0)  # Rate limiting

        except Exception as e:
            logger.debug(f"iNat API error for {species_name}: {e}")
            break

    return urls[:max_images]


# ═══════════════════════════════════════════════════════════════════════
# Flickr Downloader
# ═══════════════════════════════════════════════════════════════════════

def fetch_flickr_images(
    species_name: str,
    api_key: str,
    max_images: int = 500,
) -> List[str]:
    """
    Fetch image URLs from Flickr API.

    Returns empty list if no API key is provided.
    """
    if not api_key:
        return []

    urls = []
    search_name = species_name.replace("_", " ") + " wildlife animal"

    try:
        params = urllib.parse.urlencode({
            "method": "flickr.photos.search",
            "api_key": api_key,
            "text": search_name,
            "sort": "relevance",
            "content_type": 1,
            "media": "photos",
            "per_page": min(max_images, 500),
            "format": "json",
            "nojsoncallback": 1,
            "extras": "url_m,url_l",
        })
        api_url = f"https://api.flickr.com/services/rest/?{params}"

        req = urllib.request.Request(api_url)
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode())

        photos = data.get("photos", {}).get("photo", [])
        for photo in photos:
            url = photo.get("url_l") or photo.get("url_m")
            if url:
                urls.append(url)

    except Exception as e:
        logger.debug(f"Flickr API error for {species_name}: {e}")

    return urls[:max_images]


# ═══════════════════════════════════════════════════════════════════════
# Main Controller
# ═══════════════════════════════════════════════════════════════════════

def expand_species(
    species_list: List[str],
    output_dir: str,
    per_species: int = 1000,
    flickr_key: str = "",
    num_workers: int = 4,
):
    """
    Main expansion routine.

    Downloads images for each species from iNaturalist and Flickr,
    applies quality filters, and organizes into species folders.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    state = DownloadState(str(output_path / ".download_state.json"))

    total_new = 0
    total_skipped = 0

    for i, species in enumerate(species_list):
        current_count = state.get_count(species)

        if current_count >= per_species:
            logger.debug(f"[{i+1}/{len(species_list)}] {species}: already has {current_count} — skip")
            continue

        needed = per_species - current_count
        species_dir = output_path / species
        species_dir.mkdir(exist_ok=True)

        logger.info(
            f"[{i+1}/{len(species_list)}] {species}: "
            f"have {current_count}, need {needed} more"
        )

        # Fetch URLs from both sources
        inat_urls = fetch_inaturalist_images(species, max_images=needed)
        flickr_urls = fetch_flickr_images(species, flickr_key, max_images=needed // 2)

        all_urls = inat_urls + flickr_urls
        logger.info(f"  Found {len(all_urls)} candidate URLs (iNat={len(inat_urls)}, Flickr={len(flickr_urls)})")

        species_new = 0
        for idx, url in enumerate(all_urls):
            if species_new >= needed:
                break

            if url in state.failed_urls:
                continue

            filename = f"{species}_{current_count + species_new + 1:05d}.jpg"
            filepath = str(species_dir / filename)

            if download_image(url, filepath):
                # Check resolution
                if not check_resolution(filepath):
                    os.remove(filepath)
                    total_skipped += 1
                    continue

                # Check duplicate
                fhash = compute_file_hash(filepath)
                if fhash in state.seen_hashes:
                    os.remove(filepath)
                    total_skipped += 1
                    continue

                state.seen_hashes.add(fhash)
                state.increment(species)
                species_new += 1
                total_new += 1
            else:
                state.failed_urls.add(url)
                total_skipped += 1

        logger.info(f"  → Downloaded {species_new} new images for {species}")

        # Save state periodically
        if (i + 1) % 5 == 0:
            state.save()
            logger.info(f"  Progress saved: {total_new} new, {total_skipped} skipped")

    state.save()

    # Final summary
    total = sum(state.downloaded.values())
    species_with_data = sum(1 for v in state.downloaded.values() if v > 0)

    print("\n" + "=" * 60)
    print("  DATASET EXPANSION COMPLETE")
    print("=" * 60)
    print(f"  New images downloaded: {total_new:,}")
    print(f"  Total images:          {total:,}")
    print(f"  Species with data:     {species_with_data}")
    print(f"  Skipped (low quality): {total_skipped:,}")
    print(f"  Output directory:      {output_dir}")
    print("=" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Expand wildlife dataset using iNaturalist and Flickr APIs"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/massive_dataset",
        help="Output directory (default: data/massive_dataset)",
    )
    parser.add_argument(
        "--per-species", "-n",
        type=int, default=1000,
        help="Target images per species (default: 1000)",
    )
    parser.add_argument(
        "--species",
        type=str, default="",
        help="Comma-separated species list (default: all 250 from taxonomy)",
    )
    parser.add_argument(
        "--flickr-key",
        type=str, default="",
        help="Flickr API key (or set FLICKR_API_KEY env var)",
    )
    parser.add_argument(
        "--workers",
        type=int, default=4,
        help="Number of download threads (default: 4)",
    )

    args = parser.parse_args()

    # Species list
    if args.species:
        species_list = [s.strip().lower().replace(" ", "_") for s in args.species.split(",")]
    else:
        species_list = DEFAULT_SPECIES

    # Flickr key
    flickr_key = args.flickr_key or os.environ.get("FLICKR_API_KEY", "")

    if not flickr_key:
        logger.info("No Flickr API key — using iNaturalist only")

    expand_species(
        species_list=species_list,
        output_dir=args.output,
        per_species=args.per_species,
        flickr_key=flickr_key,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
