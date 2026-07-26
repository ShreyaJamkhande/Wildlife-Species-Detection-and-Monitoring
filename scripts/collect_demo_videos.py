"""
Wildlife Demo Video Collector
Downloads royalty-free wildlife videos from Pixabay/Pexels CDN
into the Wildlife_Demo_Dataset folder structure for demonstration.

Each species gets 1-3 curated videos (10–15 seconds, MP4).

Usage:
    python scripts/collect_demo_videos.py                    # All species
    python scripts/collect_demo_videos.py --species Tiger     # Single species
"""

import argparse
import os
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve, Request, urlopen
from urllib.error import URLError

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

DEMO_DATASET_DIR = project_root / "Wildlife_Demo_Dataset"


# ---------------------------------------------------------------------------
# Curated video URLs (Pixabay / Pexels – royalty-free CDN links)
# Each entry: species folder name, URL, filename, description, ~duration
# ---------------------------------------------------------------------------

WILDLIFE_VIDEOS = {
    # ─── MAMMALS ──────────────────────────────────────────────
    "Tiger": [
        {
            "url": "https://cdn.pixabay.com/video/2020/06/09/41476-429233236_large.mp4",
            "filename": "tiger_walking_01.mp4",
            "description": "Tiger walking in forest",
            "duration": "~10s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2021/09/09/87990-600254424_large.mp4",
            "filename": "tiger_resting_02.mp4",
            "description": "Tiger resting near water",
            "duration": "~8s",
        },
    ],
    "Lion": [
        {
            "url": "https://cdn.pixabay.com/video/2019/06/10/24421-342109177_large.mp4",
            "filename": "lion_safari_01.mp4",
            "description": "Lion in African savanna",
            "duration": "~12s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/08/22/47740-452534685_large.mp4",
            "filename": "lion_resting_02.mp4",
            "description": "Lion resting in savanna",
            "duration": "~7s",
        },
    ],
    "Leopard": [
        {
            "url": "https://cdn.pixabay.com/video/2021/01/08/61270-499428839_large.mp4",
            "filename": "leopard_tree_01.mp4",
            "description": "Leopard in tree",
            "duration": "~6s",
        },
    ],
    "Elephant": [
        {
            "url": "https://cdn.pixabay.com/video/2021/08/10/84897-586961433_large.mp4",
            "filename": "elephant_herd_01.mp4",
            "description": "Elephant herd walking",
            "duration": "~10s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/08/07/46692-448204118_large.mp4",
            "filename": "elephant_drinking_02.mp4",
            "description": "Elephant at waterhole",
            "duration": "~8s",
        },
    ],
    "Deer": [
        {
            "url": "https://cdn.pixabay.com/video/2020/04/01/34411-403773040_large.mp4",
            "filename": "deer_forest_01.mp4",
            "description": "Deer grazing in forest",
            "duration": "~11s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2019/09/22/27226-363281866_large.mp4",
            "filename": "deer_field_02.mp4",
            "description": "Deer in open field",
            "duration": "~9s",
        },
    ],
    "WildBoar": [
        {
            "url": "https://cdn.pixabay.com/video/2022/01/12/104037-666175982_large.mp4",
            "filename": "wild_boar_forest_01.mp4",
            "description": "Wild boar in forest",
            "duration": "~8s",
        },
    ],
    "Bear": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/29/28578-370060285_large.mp4",
            "filename": "bear_walking_01.mp4",
            "description": "Bear walking in forest",
            "duration": "~9s",
        },
        {
            "url": "https://cdn.pixabay.com/video/2020/05/23/39564-423143131_large.mp4",
            "filename": "bear_fishing_02.mp4",
            "description": "Bear fishing in river",
            "duration": "~12s",
        },
    ],
    "Wolf": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/02/27475-364648193_large.mp4",
            "filename": "wolf_howling_01.mp4",
            "description": "Wolf howling",
            "duration": "~7s",
        },
    ],
    "Fox": [
        {
            "url": "https://cdn.pixabay.com/video/2020/04/14/35430-408156445_large.mp4",
            "filename": "fox_walking_01.mp4",
            "description": "Red fox walking",
            "duration": "~10s",
        },
    ],
    "Monkey": [
        {
            "url": "https://cdn.pixabay.com/video/2020/03/17/33453-399207889_large.mp4",
            "filename": "monkey_playing_01.mp4",
            "description": "Monkeys playing",
            "duration": "~11s",
        },
    ],
    "Dog": [
        {
            "url": "https://cdn.pixabay.com/video/2020/09/05/49298-456413025_large.mp4",
            "filename": "dog_running_01.mp4",
            "description": "Dog running in field",
            "duration": "~8s",
        },
    ],
    # ─── BIRDS ────────────────────────────────────────────────
    "Peacock": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/05/27561-365117101_large.mp4",
            "filename": "peacock_display_01.mp4",
            "description": "Peacock displaying feathers",
            "duration": "~10s",
        },
    ],
    "Eagle": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/06/27620-365309700_large.mp4",
            "filename": "eagle_flight_01.mp4",
            "description": "Eagle soaring in sky",
            "duration": "~12s",
        },
    ],
    "Owl": [
        {
            "url": "https://cdn.pixabay.com/video/2020/02/08/32040-390729370_large.mp4",
            "filename": "owl_perched_01.mp4",
            "description": "Owl perched at night",
            "duration": "~6s",
        },
    ],
    # ─── REPTILES ─────────────────────────────────────────────
    "Snake": [
        {
            "url": "https://cdn.pixabay.com/video/2020/07/10/44160-438779929_large.mp4",
            "filename": "snake_crawling_01.mp4",
            "description": "Snake crawling on ground",
            "duration": "~7s",
        },
    ],
    "Crocodile": [
        {
            "url": "https://cdn.pixabay.com/video/2019/10/25/28272-368855558_large.mp4",
            "filename": "crocodile_basking_01.mp4",
            "description": "Crocodile basking in sun",
            "duration": "~8s",
        },
    ],
    "Lizard": [
        {
            "url": "https://cdn.pixabay.com/video/2020/06/01/40662-427122072_large.mp4",
            "filename": "lizard_sunning_01.mp4",
            "description": "Lizard sunning on rock",
            "duration": "~6s",
        },
    ],
}


# ---------------------------------------------------------------------------
# Download progress
# ---------------------------------------------------------------------------

def download_progress_hook(count, block_size, total_size):
    """Display download progress bar."""
    if total_size > 0:
        pct = min(100, int(count * block_size * 100 / total_size))
        bar = "█" * (pct // 4) + "░" * (25 - pct // 4)
        size_mb = total_size / (1024 * 1024)
        print(f"\r    [{bar}] {pct:3d}% of {size_mb:.1f}MB", end="", flush=True)


def download_video(species, video_info, output_dir):
    """Download a single video file."""
    species_dir = output_dir / species
    species_dir.mkdir(parents=True, exist_ok=True)

    filepath = species_dir / video_info["filename"]

    if filepath.exists():
        size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"    ✓ {video_info['filename']} already exists ({size_mb:.1f}MB)")
        return True

    url = video_info["url"]
    desc = video_info.get("description", "")
    duration = video_info.get("duration", "")

    print(f"    ↓ {video_info['filename']} — {desc} ({duration})")

    try:
        urlretrieve(url, str(filepath), download_progress_hook)
        print()  # newline after progress bar

        size_mb = filepath.stat().st_size / (1024 * 1024)
        if size_mb < 0.1:
            filepath.unlink(missing_ok=True)
            print(f"    ✗ File too small ({size_mb:.2f}MB), removed")
            return False

        print(f"    ✓ Saved ({size_mb:.1f}MB)")
        return True

    except Exception as e:
        filepath.unlink(missing_ok=True)
        print(f"\n    ✗ Download failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Wildlife Demo Video Collector")
    parser.add_argument("--species", type=str, default=None,
                        help="Single species (e.g., 'Tiger')")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: Wildlife_Demo_Dataset)")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else DEMO_DATASET_DIR

    print("╔══════════════════════════════════════════════════════════╗")
    print("║       Wildlife Demo Video Collector                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Output: {output_dir}")
    print(f"  Species: {len(WILDLIFE_VIDEOS)}")
    print()

    if args.species:
        if args.species in WILDLIFE_VIDEOS:
            videos = WILDLIFE_VIDEOS[args.species]
            print(f"  {args.species}: {len(videos)} video(s)")
            for v in videos:
                download_video(args.species, v, output_dir)
                time.sleep(1)
        else:
            print(f"  ✗ Unknown species: '{args.species}'")
            print(f"  Available: {', '.join(WILDLIFE_VIDEOS.keys())}")
    else:
        total = 0
        success = 0
        for species, videos in WILDLIFE_VIDEOS.items():
            print(f"\n  {species}: {len(videos)} video(s)")
            for v in videos:
                total += 1
                if download_video(species, v, output_dir):
                    success += 1
                time.sleep(1)

        print(f"\n{'═'*60}")
        print(f"  COMPLETE — {success}/{total} videos downloaded")
        print(f"{'═'*60}")


if __name__ == "__main__":
    main()
