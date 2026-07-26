"""
Wildlife Video Collector
Downloads real-world wildlife videos from free sources (Pixabay CDN) and
organizes them by species for frame extraction.

Usage:
    python scripts/collect_wildlife_videos.py              # Download all
    python scripts/collect_wildlife_videos.py --species tiger lion
"""

import argparse
import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime

import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Curated wildlife video collection  (Pixabay / Pexels – royalty-free)
# Each entry: species, url, description, approximate duration
# ---------------------------------------------------------------------------

WILDLIFE_VIDEOS = {
    # ─── MAMMALS ──────────────────────────────────────────────
    "tiger": [
        {
            "url": "https://cdn.pixabay.com/video/2020/07/30/46015-445073587_large.mp4",
            "filename": "tiger_walking_01.mp4",
            "description": "Tiger walking in forest",
            "duration": "~8s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2021/04/01/70184-534223476_large.mp4",
            "filename": "tiger_resting_02.mp4",
            "description": "Tiger resting by water",
            "duration": "~10s",
        },
    ],
    "lion": [
        {
            "url": "https://cdn.pixabay.com/video/2019/03/29/22598-328092976_large.mp4",
            "filename": "lion_safari_01.mp4",
            "description": "Lions in safari environment",
            "duration": "~8s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/08/22/47740-452534685_large.mp4",
            "filename": "lion_resting_02.mp4",
            "description": "Lion resting in savanna",
            "duration": "~7s",
        },
    ],
    "elephant": [
        {
            "url": "https://cdn.pixabay.com/video/2021/08/10/84897-586961433_large.mp4",
            "filename": "elephant_herd_01.mp4",
            "description": "Elephant herd walking",
            "duration": "~10s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2019/07/08/25028-347296934_large.mp4",
            "filename": "elephant_drinking_02.mp4",
            "description": "Elephant at watering hole",
            "duration": "~9s",
        },
    ],
    "deer": [
        {
            "url": "https://cdn.pixabay.com/video/2020/04/19/35907-413292046_large.mp4",
            "filename": "deer_walking_01.mp4",
            "description": "Deer walking in forest",
            "duration": "~8s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/09/06/49198-457413710_large.mp4",
            "filename": "deer_grazing_02.mp4",
            "description": "Deer grazing in meadow",
            "duration": "~7s",
        },
    ],
    "leopard": [
        {
            "url": "https://cdn.pixabay.com/video/2021/01/08/61270-499428839_large.mp4",
            "filename": "leopard_tree_01.mp4",
            "description": "Leopard in tree",
            "duration": "~6s",
        },
    ],
    "bear": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/29/28578-370060285_large.mp4",
            "filename": "bear_walking_01.mp4",
            "description": "Bear walking in forest",
            "duration": "~9s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/05/25/40573-425023773_large.mp4",
            "filename": "bear_fishing_02.mp4",
            "description": "Bear fishing in river",
            "duration": "~8s",
        },
    ],

    # ─── BIRDS ────────────────────────────────────────────────
    "eagle": [
        {
            "url": "https://cdn.pixabay.com/video/2019/06/03/24246-340362199_large.mp4",
            "filename": "eagle_flying_01.mp4",
            "description": "Eagle soaring in sky",
            "duration": "~7s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/10/10/51695-467936834_large.mp4",
            "filename": "eagle_perched_02.mp4",
            "description": "Eagle perched on branch",
            "duration": "~6s",
        },
    ],
    "peacock": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/05/27561-365117101_large.mp4",
            "filename": "peacock_display_01.mp4",
            "description": "Peacock displaying feathers",
            "duration": "~10s",
        },
    ],
    "owl": [
        {
            "url": "https://cdn.pixabay.com/video/2020/02/08/32040-390729370_large.mp4",
            "filename": "owl_perched_01.mp4",
            "description": "Owl perched at night",
            "duration": "~6s",
        },
    ],
    "penguin": [
        {
            "url": "https://cdn.pixabay.com/video/2019/11/18/29382-374753806_large.mp4",
            "filename": "penguin_colony_01.mp4",
            "description": "Penguin colony on ice",
            "duration": "~9s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/06/04/41115-428109927_large.mp4",
            "filename": "penguin_walking_02.mp4",
            "description": "Penguins walking in line",
            "duration": "~8s",
        },
    ],

    # ─── REPTILES ─────────────────────────────────────────────
    "snake": [
        {
            "url": "https://cdn.pixabay.com/video/2020/07/10/44160-438779929_large.mp4",
            "filename": "snake_crawling_01.mp4",
            "description": "Snake crawling on ground",
            "duration": "~7s",
        },
    ],
    "crocodile": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/25/28272-368855558_large.mp4",
            "filename": "crocodile_basking_01.mp4",
            "description": "Crocodile basking in sun",
            "duration": "~8s",
        },
    ],
    "lizard": [
        {
            "url": "https://cdn.pixabay.com/video/2019/08/30/26643-359028729_large.mp4",
            "filename": "lizard_sunbathing_01.mp4",
            "description": "Lizard sunbathing on rock",
            "duration": "~5s",
        },
    ],
    "turtle": [
        {
            "url": "https://cdn.pixabay.com/video/2020/04/02/34549-405011866_large.mp4",
            "filename": "turtle_swimming_01.mp4",
            "description": "Turtle swimming underwater",
            "duration": "~8s",
        },
    ],

    # ─── AMPHIBIANS ───────────────────────────────────────────
    "frog": [
        {
            "url": "https://cdn.pixabay.com/video/2020/01/20/31362-386879174_large.mp4",
            "filename": "frog_pond_01.mp4",
            "description": "Frog on lily pad",
            "duration": "~6s",
        },
    ],
    "salamander": [
        {
            "url": "https://cdn.pixabay.com/video/2019/09/17/27142-362375116_large.mp4",
            "filename": "salamander_forest_01.mp4",
            "description": "Salamander on forest floor",
            "duration": "~5s",
        },
    ],
}


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------

def download_progress_hook(count, block_size, total_size):
    """Display download progress bar."""
    if total_size <= 0:
        return
    percent = min(int(count * block_size * 100 / total_size), 100)
    mb_done = (count * block_size) / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    bar_len = 30
    filled = int(bar_len * percent / 100)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"\r     [{bar}] {percent}% ({mb_done:.1f}/{mb_total:.1f} MB)",
          end="", flush=True)


def download_video(species, video_info, output_dir):
    """Download a single video file."""
    species_dir = Path(output_dir) / species
    species_dir.mkdir(parents=True, exist_ok=True)

    filepath = species_dir / video_info["filename"]

    if filepath.exists():
        size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"     ✓ {video_info['filename']} (cached, {size_mb:.1f} MB)")
        return True, filepath

    print(f"\n     📹 {video_info['description']}")
    print(f"        File: {video_info['filename']} ({video_info['duration']})")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    try:
        req = urllib.request.Request(video_info["url"], headers=headers)
        with urllib.request.urlopen(req) as response:
            total_size = int(response.getheader('Content-Length', 0))
            block_size = 8192
            
            with open(filepath, "wb") as f:
                downloaded = 0
                while True:
                    buffer = response.read(block_size)
                    if not buffer:
                        break
                    f.write(buffer)
                    downloaded += len(buffer)
                    download_progress_hook(downloaded, 1, total_size)
                    
        size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"\n     ✓ Downloaded ({size_mb:.1f} MB)")
        return True, filepath
    except Exception as e:
        print(f"\n     ✗ Failed: {e}")
        # Clean up partial download
        if filepath.exists():
            filepath.unlink()
        return False, None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Wildlife Video Collector")
    parser.add_argument("--species", nargs="+", default=None,
                        help="Download videos for specific species only")
    parser.add_argument("--output", type=str, default=None,
                        help="Override output directory")
    args = parser.parse_args()

    # Load config for output path
    try:
        with open(project_root / "configs" / "dataset_config.yaml") as f:
            config = yaml.safe_load(f)
        output_dir = args.output or str(project_root / config["paths"]["raw_videos"])
    except Exception:
        output_dir = args.output or str(project_root / "data" / "raw" / "wildlife_videos")

    # Filter species if specified
    videos_to_download = WILDLIFE_VIDEOS
    if args.species:
        videos_to_download = {
            k: v for k, v in WILDLIFE_VIDEOS.items() if k in args.species
        }

    total_videos = sum(len(v) for v in videos_to_download.values())

    print("╔══════════════════════════════════════════════════════════╗")
    print("║         Wildlife Video Collector (Pixabay)             ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Species with videos: {len(videos_to_download)}")
    print(f"  Total videos: {total_videos}")
    print(f"  Output: {output_dir}")
    print()

    # Download all
    manifest = []
    success_count = 0

    for species, video_list in videos_to_download.items():
        print(f"\n{'─'*60}")
        print(f"  🎬 {species.upper()} ({len(video_list)} videos)")
        print(f"{'─'*60}")

        for video_info in video_list:
            ok, filepath = download_video(species, video_info, output_dir)
            if ok:
                success_count += 1
                manifest.append({
                    "species": species,
                    "filename": video_info["filename"],
                    "description": video_info["description"],
                    "duration": video_info["duration"],
                    "source": "pixabay",
                    "url": video_info["url"],
                    "path": str(filepath) if filepath else None,
                    "timestamp": datetime.now().isoformat(),
                })

            time.sleep(0.5)  # Be nice to the server

    # Save manifest
    manifest_dir = Path(project_root) / "data" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "video_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n\n{'═'*60}")
    print(f"  VIDEO COLLECTION COMPLETE")
    print(f"{'═'*60}")
    print(f"  Downloaded: {success_count}/{total_videos} videos")
    print(f"  Output: {output_dir}")
    print(f"  Manifest: {manifest_path}")
    print(f"\n{'═'*60}")
    print(f"  Next step: python scripts/extract_video_frames.py")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
