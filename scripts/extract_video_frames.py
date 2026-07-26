"""
Video Frame Extractor
Extracts frames from wildlife videos at regular intervals to augment
the image dataset with video-derived frames.

Usage:
    python scripts/extract_video_frames.py
    python scripts/extract_video_frames.py --interval 15 --max-frames 20
    python scripts/extract_video_frames.py --species tiger lion
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def compute_blur_score(frame):
    """Compute Laplacian variance as a blur/quality metric."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract_frames_from_video(video_path, output_dir, interval=10,
                               max_frames=30, min_quality=30.0):
    """
    Extract frames from a video file.

    Args:
        video_path: Path to input video
        output_dir: Directory to save frames
        interval: Extract every Nth frame
        max_frames: Maximum frames to extract
        min_quality: Minimum Laplacian variance (skip blurry frames)

    Returns:
        list of saved frame paths
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"     ✗ Cannot open: {video_path.name}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    species_name = video_path.parent.name
    video_stem = video_path.stem

    output_path = Path(output_dir) / species_name
    output_path.mkdir(parents=True, exist_ok=True)

    saved_frames = []
    frame_idx = 0
    extracted = 0

    print(f"     📽 {video_path.name} ({duration:.1f}s, {total_frames} frames, {fps:.0f} fps)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % interval == 0 and extracted < max_frames:
            # Check frame quality
            quality = compute_blur_score(frame)
            if quality >= min_quality:
                filename = f"{video_stem}_frame{frame_idx:06d}.jpg"
                filepath = output_path / filename

                if not filepath.exists():
                    cv2.imwrite(str(filepath), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])

                saved_frames.append({
                    "filename": filename,
                    "species": species_name,
                    "source_video": video_path.name,
                    "frame_index": frame_idx,
                    "timestamp_sec": frame_idx / fps if fps > 0 else 0,
                    "blur_score": round(quality, 2),
                    "path": str(filepath),
                })
                extracted += 1

        frame_idx += 1

    cap.release()
    print(f"        ✅ Extracted {extracted} frames (skipped {frame_idx - extracted} low-quality)")
    return saved_frames


def main():
    parser = argparse.ArgumentParser(description="Video Frame Extractor")
    parser.add_argument("--input", type=str, default=None,
                        help="Input video directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Output frames directory (merged with images)")
    parser.add_argument("--interval", type=int, default=10,
                        help="Extract every Nth frame (default: 10)")
    parser.add_argument("--max-frames", type=int, default=30,
                        help="Max frames per video (default: 30)")
    parser.add_argument("--min-quality", type=float, default=30.0,
                        help="Min blur score threshold (default: 30.0)")
    parser.add_argument("--species", nargs="+", default=None,
                        help="Process only specific species")
    args = parser.parse_args()

    # Load config
    try:
        with open(project_root / "configs" / "dataset_config.yaml") as f:
            config = yaml.safe_load(f)
        input_dir = args.input or str(project_root / config["paths"]["raw_videos"])
        output_dir = args.output or str(project_root / config["paths"]["raw_images"])
    except Exception:
        input_dir = args.input or str(project_root / "data" / "raw" / "wildlife_videos")
        output_dir = args.output or str(project_root / "data" / "raw" / "wildlife")

    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"✗ Video directory not found: {input_dir}")
        print("  Run collect_wildlife_videos.py first")
        return

    print("╔══════════════════════════════════════════════════════════╗")
    print("║            Video Frame Extractor                       ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Input:    {input_dir}")
    print(f"  Output:   {output_dir}")
    print(f"  Interval: every {args.interval} frames")
    print(f"  Max/vid:  {args.max_frames} frames")
    print()

    all_extracted = []

    # Walk through species directories
    for species_dir in sorted(input_path.iterdir()):
        if not species_dir.is_dir():
            continue

        species_name = species_dir.name
        if args.species and species_name not in args.species:
            continue

        videos = list(species_dir.glob("*.mp4")) + list(species_dir.glob("*.avi"))
        if not videos:
            continue

        print(f"\n{'─'*60}")
        print(f"  🦁 {species_name.upper()} ({len(videos)} videos)")
        print(f"{'─'*60}")

        for video_path in videos:
            frames = extract_frames_from_video(
                video_path=video_path,
                output_dir=output_dir,
                interval=args.interval,
                max_frames=args.max_frames,
                min_quality=args.min_quality,
            )
            all_extracted.extend(frames)

    # Save manifest
    manifest_dir = project_root / "data" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "frame_extraction_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(all_extracted, f, indent=2)

    print(f"\n\n{'═'*60}")
    print(f"  FRAME EXTRACTION COMPLETE")
    print(f"{'═'*60}")
    print(f"  Total frames extracted: {len(all_extracted)}")
    print(f"  Manifest: {manifest_path}")
    print(f"\n{'═'*60}")
    print(f"  Next step: python scripts/preprocess_dataset.py")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
