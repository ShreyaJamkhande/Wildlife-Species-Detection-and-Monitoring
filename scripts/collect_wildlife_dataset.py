"""
scripts/collect_wildlife_dataset.py
====================================
Wildlife dataset downloader for the wildlife-cv-project.

Saves everything into your existing project's data/ folder:

    data/
    ├── raw/
    │   ├── inaturalist/<species>/     ← iNaturalist images + .txt labels
    │   ├── lila_bc/<species>/         ← Camera trap images + .txt labels
    │   └── openimages/<species>/      ← Open Images + .txt labels
    ├── images/
    │   ├── train/                     ← Final YOLO-ready images (80%)
    │   ├── val/                       ← Validation split (10%)
    │   └── test/                      ← Test split (10%)
    ├── labels/
    │   ├── train/                     ← YOLO .txt annotation files
    │   ├── val/
    │   └── test/
    ├── dataset.yaml                   ← YOLO training config (auto-written)
    └── wildlife_monitoring.db         ← Your existing SQLite DB (untouched)

Sources:
    1. iNaturalist  — research-grade observations (free API, no key)
    2. LILA BC      — real camera trap images (Snapshot Serengeti, Caltech, WCS, Idaho)
    3. Open Images  — large-scale bounding box annotations

Usage:
    # Full pipeline — download all 3 sources, balance, split
    python scripts/collect_wildlife_dataset.py

    # Skip download, only balance + augment + split existing raw data
    python scripts/collect_wildlife_dataset.py --skip-download

    # Download only one source
    python scripts/collect_wildlife_dataset.py --source inaturalist
    python scripts/collect_wildlife_dataset.py --source lila
    python scripts/collect_wildlife_dataset.py --source openimages

    # Limit images per species (good for quick testing)
    python scripts/collect_wildlife_dataset.py --per-species 100

    # Use a different data directory
    python scripts/collect_wildlife_dataset.py --data-dir data/
"""

import argparse
import csv
import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import yaml
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# ── optional packages ──────────────────────────────────────────────
try:
    from pyinaturalist import get_observations
    HAS_INAT = True
except ImportError:
    HAS_INAT = False
    print("[WARN] pyinaturalist not installed — iNaturalist disabled.")
    print("       Fix: pip install pyinaturalist")

try:
    import albumentations as A
    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False
    print("[WARN] albumentations not installed — augmentation disabled.")
    print("       Fix: pip install albumentations")


# ══════════════════════════════════════════════════════════════════
# 1.  SPECIES CATALOG  
# ══════════════════════════════════════════════════════════════════

SPECIES_CATALOG = {
    "dog": {"taxon_id": None, "tier": "common"},
    "cat": {"taxon_id": None, "tier": "common"},
    "horse": {"taxon_id": None, "tier": "common"},
    "cow": {"taxon_id": None, "tier": "common"},
    "sheep": {"taxon_id": None, "tier": "common"},
    "goat": {"taxon_id": None, "tier": "common"},
    "elephant": {"taxon_id": None, "tier": "common"},
    "bear": {"taxon_id": None, "tier": "common"},
    "zebra": {"taxon_id": None, "tier": "common"},
    "giraffe": {"taxon_id": None, "tier": "common"},
    "deer": {"taxon_id": None, "tier": "common"},
    "monkey": {"taxon_id": None, "tier": "common"},
    "bird": {"taxon_id": None, "tier": "common"},
    "snake": {"taxon_id": None, "tier": "common"},
    "lizard": {"taxon_id": None, "tier": "common"},
    "frog": {"taxon_id": None, "tier": "common"},
}

CLASS_NAMES: List[str]       = sorted(SPECIES_CATALOG.keys())
CLASS_MAP:   Dict[str, int]  = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_NAME:  Dict[int, str]  = {v: k for k, v in CLASS_MAP.items()}
ID_TO_TIER:  Dict[int, str]  = {
    CLASS_MAP[k]: v["tier"] for k, v in SPECIES_CATALOG.items()
}

# Balance targets per tier
TARGETS = {"common": 1500, "uncommon": 800, "rare": 400}

# LILA BC datasets — camera trap images (highest domain match)
LILA_DATASETS = [
    {
        "name": "snapshot_serengeti",
        "manifest": "https://lila.science/public/snapshot-serengeti.json",
    },
    {
        "name": "caltech_camera_traps",
        "manifest": "https://lila.science/public/caltech-camera-traps.json",
    },
]

# LILA category name → our species key
LILA_NAME_MAP: Dict[str, str] = {
    "lion":           "african_lion",
    "leopard":        "african_leopard",
    "cheetah":        "cheetah",
    "hyena":          "spotted_hyena",
    "wild dog":       "african_wild_dog",
    "elephant":       "african_elephant",
    "buffalo":        "african_buffalo",
    "hippopotamus":   "hippopotamus",
    "giraffe":        "giraffe",
    "zebra":          "plains_zebra",
    "warthog":        "common_warthog",
    "wildebeest":     "blue_wildebeest",
    "impala":         "common_impala",
    "gazelle":        "thomson_gazelle",
    "eland":          "common_eland",
    "kudu":           "greater_kudu",
    "waterbuck":      "waterbuck",
    "hartebeest":     "hartebeest",
    "topi":           "topi",
    "ostrich":        "ostrich",
    "aardvark":       "aardvark",
    "civet":          "african_civet",
    "serval":         "serval",
    "jackal":         "black_backed_jackal",
    "mongoose":       "banded_mongoose",
    "hare":           "snowshoe_hare",
    "rabbit":         "eastern_cottontail",
    "porcupine":      "north_american_porcupine",
    "deer":           "white_tailed_deer",
    "mule deer":      "mule_deer",
    "elk":            "elk",
    "moose":          "moose",
    "coyote":         "coyote",
    "fox":            "red_fox",
    "wolf":           "gray_wolf",
    "bear":           "american_black_bear",
    "raccoon":        "raccoon",
    "opossum":        "virginia_opossum",
    "squirrel":       "eastern_grey_squirrel",
    "skunk":          "striped_skunk",
    "pronghorn":      "pronghorn",
    "bighorn sheep":  "bighorn_sheep",
    "mountain goat":  "mountain_goat",
    "bison":          "american_bison",
}

# Open Images label code → our species key
OI_CLASS_MAP = {
    "/m/01yrx": "dog",
    "/m/01lrl": "cat",
    "/m/03k3r": "horse",
    "/m/01gcw": "cow",
    "/m/07bgp": "sheep",
    "/m/01bqk0": "elephant",
    "/m/01dws": "bear",
    "/m/0898b": "zebra",
    "/m/03bk1": "giraffe",
    "/m/09d5_": "deer",
    "/m/0bt9lr": "monkey",
    "/m/015p6": "bird",
    "/m/05n4y": "snake",
    "/m/03xxp": "lizard",
    "/m/09k_b": "frog",
}


# ══════════════════════════════════════════════════════════════════
# 2.  DIRECTORY SETUP
# ══════════════════════════════════════════════════════════════════

def setup_dirs(data_dir: Path) -> Dict[str, Path]:
    dirs = {
        "raw_inat":  data_dir / "raw" / "inaturalist",
        "raw_lila":  data_dir / "raw" / "lila_bc",
        "raw_oi":    data_dir / "raw" / "openimages",
        "img_train": data_dir / "images" / "train",
        "img_val":   data_dir / "images" / "val",
        "img_test":  data_dir / "images" / "test",
        "lbl_train": data_dir / "labels" / "train",
        "lbl_val":   data_dir / "labels" / "val",
        "lbl_test":  data_dir / "labels" / "test",
        "cache":     data_dir / ".cache",
        "logs":      data_dir / "logs",
        "work_img":  data_dir / "_work" / "images",
        "work_lbl":  data_dir / "_work" / "labels",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# ══════════════════════════════════════════════════════════════════
# 3.  DOWNLOAD HELPERS  (retry + resume)
# ══════════════════════════════════════════════════════════════════

def download_file(
    url: str,
    dest: Path,
    desc: str       = "",
    max_retries: int = 5,
    timeout: int     = 30,
    chunk_size: int  = 8192,
) -> bool:
    """Stream-download with resume support and exponential-backoff retry."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        headers     = {}
        start_bytes = tmp.stat().st_size if tmp.exists() else 0
        if start_bytes:
            headers["Range"] = f"bytes={start_bytes}-"

        try:
            r = requests.get(url, stream=True, headers=headers,
                             timeout=timeout)
            if r.status_code == 416:
                tmp.rename(dest)
                return True
            r.raise_for_status()

            total = int(r.headers.get("content-length", 0)) + start_bytes
            mode  = "ab" if start_bytes else "wb"

            with open(tmp, mode) as f, tqdm(
                total=total, initial=start_bytes,
                unit="B", unit_scale=True,
                desc=(desc or dest.name)[:38],
                ncols=88, leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))

            tmp.rename(dest)
            return True

        except (requests.ConnectionError, requests.Timeout,
                requests.HTTPError) as e:
            wait = 2 ** attempt
            print(f"\n  [retry {attempt}/{max_retries}] {e} — waiting {wait}s")
            time.sleep(wait)

    print(f"  [FAILED] Could not download: {url}")
    return False


def load_cache(cache_dir: Path) -> Dict[str, str]:
    p = cache_dir / "downloaded.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_cache(cache_dir: Path, cache: Dict[str, str]):
    p = cache_dir / "downloaded.json"
    p.write_text(json.dumps(cache, indent=2))


# ══════════════════════════════════════════════════════════════════
# 4.  iNATURALIST DOWNLOADER
# ══════════════════════════════════════════════════════════════════

def download_inaturalist(
    out_dir:     Path,
    cache:       Dict[str, str],
    cache_dir:   Path,
    per_species: int = 300,
) -> Counter:
    if not HAS_INAT:
        print("  [SKIP] iNaturalist — install pyinaturalist first")
        return Counter()

    print("\n── iNaturalist ───────────────────────────────────────────")
    counts: Counter = Counter()

    for species_key, meta in tqdm(SPECIES_CATALOG.items(),
                                  desc="iNat species", ncols=88):
        taxon_id = meta.get("taxon_id")
        if not taxon_id:
            continue

        class_id = CLASS_MAP[species_key]
        sp_dir   = out_dir / species_key
        sp_dir.mkdir(exist_ok=True)

        existing = len(list(sp_dir.glob("*.jpg")))
        needed   = max(0, per_species - existing)
        if needed == 0:
            counts[class_id] += existing
            continue

        try:
            results = get_observations(
                taxon_id=taxon_id,
                quality_grade="research",
                photos=True,
                per_page=min(needed + 20, 200),
                page=1,
                order_by="votes",
            )
            observations = results.get("results", [])
        except Exception as e:
            print(f"\n  [WARN] iNat {species_key}: {e}")
            continue

        downloaded = 0
        for obs in observations:
            if downloaded >= needed:
                break

            photos = obs.get("photos", [])
            if not photos:
                continue

            url    = (photos[0].get("url") or "").replace("square", "large")
            obs_id = str(obs.get("id", ""))
            key    = f"inat_{obs_id}"
            dest   = sp_dir / f"{obs_id}.jpg"

            if key in cache or dest.exists():
                cache[key] = str(dest)
                downloaded += 1
                counts[class_id] += 1
                continue

            if not download_file(url, dest):
                continue

            # iNaturalist photos are usually animal-centred → 80% bbox
            lbl = sp_dir / f"{obs_id}.txt"
            lbl.write_text(
                f"{class_id} 0.500000 0.500000 0.800000 0.800000\n"
            )
            cache[key] = str(dest)
            downloaded += 1
            counts[class_id] += 1
            time.sleep(0.05)   # be polite to the API

        save_cache(cache_dir, cache)

    print(f"  iNaturalist total: {sum(counts.values()):,} images")
    return counts


# ══════════════════════════════════════════════════════════════════
# 5.  LILA BC DOWNLOADER
# ══════════════════════════════════════════════════════════════════

def download_lila_bc(
    out_dir:     Path,
    cache:       Dict[str, str],
    cache_dir:   Path,
    per_species: int = 500,
) -> Counter:
    print("\n── LILA BC (camera traps) ────────────────────────────────")
    counts: Counter = Counter()

    for ds in LILA_DATASETS:
        name      = ds["name"]
        json_path = cache_dir / f"{name}.json"

        # Download & extract manifest if not cached
        if not json_path.exists():
            zip_path = cache_dir / f"{name}.zip"
            print(f"  Downloading manifest: {name}")
            if not download_file(ds["manifest"], zip_path, desc=name):
                continue
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    json_files = [f for f in zf.namelist()
                                  if f.endswith(".json")]
                    if json_files:
                        data = json.loads(zf.read(json_files[0]))
                        json_path.write_text(json.dumps(data))
                zip_path.unlink(missing_ok=True)
            except Exception as e:
                print(f"  [WARN] {name} extract error: {e}")
                continue

        try:
            data = json.loads(json_path.read_text())
        except Exception as e:
            print(f"  [WARN] {name} read error: {e}")
            continue

        cat_by_id = {c["id"]: c["name"].lower().strip()
                     for c in data.get("categories", [])}
        img_by_id = {i["id"]: i for i in data.get("images", [])}

        ann_by_cat: Dict[int, List[dict]] = defaultdict(list)
        for ann in data.get("annotations", []):
            ann_by_cat[ann.get("category_id")].append(ann)

        print(f"  {name}: {len(cat_by_id)} categories, "
              f"{len(img_by_id)} images")

        for cat_id, cat_name in cat_by_id.items():
            # Map LILA name → our species key
            species_key = LILA_NAME_MAP.get(cat_name)
            if species_key is None:
                for lila_k, sp_k in LILA_NAME_MAP.items():
                    if lila_k in cat_name or cat_name in lila_k:
                        species_key = sp_k
                        break
            if species_key is None:
                continue

            class_id = CLASS_MAP.get(species_key)
            if class_id is None:
                continue

            sp_dir = out_dir / species_key
            sp_dir.mkdir(exist_ok=True)

            existing   = len(list(sp_dir.glob(f"{name}_*.jpg")))
            if existing >= per_species:
                counts[class_id] += existing
                continue

            anns = list(ann_by_cat[cat_id])
            random.shuffle(anns)
            downloaded = 0

            for ann in anns:
                if downloaded >= (per_species - existing):
                    break

                img_meta = img_by_id.get(ann.get("image_id"))
                if img_meta is None:
                    continue

                img_url = (img_meta.get("url") or
                           img_meta.get("download_url") or "")
                if not img_url:
                    continue

                fname = f"{name}_{downloaded:06d}.jpg"
                key   = f"lila_{name}_{ann.get('image_id', '')}"
                dest  = sp_dir / fname

                if key in cache or dest.exists():
                    downloaded += 1
                    counts[class_id] += 1
                    continue

                if not download_file(img_url, dest,
                                     desc=f"{name[:16]}"):
                    continue

                # Write YOLO label from COCO bbox
                try:
                    iw = img_meta.get("width",  640)
                    ih = img_meta.get("height", 480)
                    x, y, w, h = ann.get("bbox", [0, 0, iw, ih])
                    cx = (x + w / 2) / iw
                    cy = (y + h / 2) / ih
                    bw, bh = w / iw, h / ih
                    lbl = sp_dir / fname.replace(".jpg", ".txt")
                    lbl.write_text(
                        f"{class_id} {cx:.6f} {cy:.6f} "
                        f"{bw:.6f} {bh:.6f}\n"
                    )
                except Exception:
                    pass

                cache[key] = str(dest)
                downloaded += 1
                counts[class_id] += 1

            save_cache(cache_dir, cache)

    print(f"  LILA BC total: {sum(counts.values()):,} images")
    return counts


# ══════════════════════════════════════════════════════════════════
# 6.  OPEN IMAGES DOWNLOADER
# ══════════════════════════════════════════════════════════════════

def download_openimages(
    out_dir:   Path,
    cache:     Dict[str, str],
    cache_dir: Path,
    per_class: int = 300,
) -> Counter:
    print("\n── Open Images ───────────────────────────────────────────")
    counts: Counter = Counter()
    target_codes    = set(OI_CLASS_MAP.keys())

    # Download bbox annotation CSV (~1 GB)
    bbox_csv = cache_dir / "oi_bbox_train.csv"
    if not bbox_csv.exists():
        print("  Downloading Open Images bbox CSV (~1GB) ...")
        url = ("https://storage.googleapis.com/openimages/v6/"
               "train-annotations-bbox.csv")
        if not download_file(url, bbox_csv, desc="OI bbox CSV"):
            print("  [WARN] OI CSV download failed — skipping")
            return counts

    # Parse CSV for matching label codes
    print("  Parsing Open Images annotations ...")
    records: Dict[str, List[dict]] = {}
    try:
        with open(bbox_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lbl = row.get("LabelName", "")
                if lbl not in target_codes:
                    continue
                img_id = row["ImageID"]
                records.setdefault(img_id, []).append({
                    "label": lbl,
                    "x1":    float(row["XMin"]),
                    "y1":    float(row["YMin"]),
                    "x2":    float(row["XMax"]),
                    "y2":    float(row["YMax"]),
                })
    except Exception as e:
        print(f"  [WARN] OI CSV parse error: {e}")
        return counts

    print(f"  Found {len(records):,} matching images")
    label_counts: Counter = Counter()

    for img_id, anns in tqdm(records.items(), desc="OI images", ncols=88):
        if all(label_counts.get(a["label"], 0) >= per_class for a in anns):
            continue

        species_key = None
        for ann in anns:
            species_key = OI_CLASS_MAP.get(ann["label"])
            if species_key:
                break
        if species_key is None:
            continue

        class_id = CLASS_MAP.get(species_key)
        if class_id is None:
            continue

        sp_dir = out_dir / species_key
        sp_dir.mkdir(exist_ok=True)
        dest   = sp_dir / f"oi_{img_id}.jpg"
        key    = f"oi_{img_id}"

        if key in cache or dest.exists():
            counts[class_id] += 1
            continue

        url = (f"https://storage.googleapis.com/openimages/web/"
               f"train/{img_id}.jpg")
        if not download_file(url, dest, desc=f"OI {img_id[:10]}"):
            continue

        # Write YOLO labels (OI coords are already normalised 0–1)
        lbl_lines = []
        for ann in anns:
            cx = (ann["x1"] + ann["x2"]) / 2
            cy = (ann["y1"] + ann["y2"]) / 2
            bw = ann["x2"] - ann["x1"]
            bh = ann["y2"] - ann["y1"]
            lbl_lines.append(
                f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            )
        lbl_path = sp_dir / f"oi_{img_id}.txt"
        lbl_path.write_text("\n".join(lbl_lines))

        cache[key] = str(dest)
        counts[class_id] += 1
        for ann in anns:
            label_counts[ann["label"]] += 1

    save_cache(cache_dir, cache)
    print(f"  Open Images total: {sum(counts.values()):,} images")
    return counts


# ══════════════════════════════════════════════════════════════════
# 7.  AUGMENTATION
# ══════════════════════════════════════════════════════════════════

def build_pipeline():
    if not HAS_ALBUM:
        return None
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.25,
                           rotate_limit=12,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.4),
        A.Downscale(scale_min=0.45, scale_max=0.90, p=0.5),
        A.ImageCompression(quality_lower=25, quality_upper=90, p=0.6),
        A.GaussianBlur(blur_limit=(3, 9), p=0.35),
        A.MotionBlur(blur_limit=11, p=0.30),
        A.RandomBrightnessContrast(brightness_limit=(-0.65, 0.15),
                                   contrast_limit=(-0.30, 0.45), p=0.85),
        A.RandomGamma(gamma_limit=(35, 195), p=0.50),
        A.RandomShadow(num_shadows_lower=1, num_shadows_upper=4, p=0.45),
        A.HueSaturationValue(hue_shift_limit=22, sat_shift_limit=40,
                             val_shift_limit=25, p=0.60),
        A.ToGray(p=0.12),
        A.RandomFog(fog_coef_lower=0.05, fog_coef_upper=0.40, p=0.20),
        A.RandomRain(brightness_coefficient=0.90, p=0.12),
        A.CoarseDropout(max_holes=10, max_height=80, max_width=80,
                        min_holes=2, min_height=20, min_width=20, p=0.40),
    ], bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.25,
        min_area=400,
    ))


def to_night_ir(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    noise = np.random.normal(0, random.randint(8, 35), gray.shape).astype(np.int16)
    gray  = np.clip(gray.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    gray  = np.clip(gray * random.uniform(0.25, 0.65), 0, 255).astype(np.uint8)
    return cv2.merge([(gray * 0.15).astype(np.uint8),
                      (gray * 0.90).astype(np.uint8),
                      (gray * 0.15).astype(np.uint8)])


def to_thermal(img: np.ndarray) -> np.ndarray:
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w  = gray.shape
    y, x  = np.ogrid[:h, :w]
    dist  = np.sqrt((x - w//2)**2 + (y - h//2)**2)
    boost = np.clip(1.0 + (1.0 - dist / max(dist.max(), 1)) * 0.55, 1.0, 1.6)
    gray  = np.clip(gray * boost, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def augment_image(
    img_path: Path,
    lbl_path: Path,
    out_img:  Path,
    out_lbl:  Path,
    pipeline,
    n:            int   = 2,
    night_prob:   float = 0.35,
) -> int:
    img = cv2.imread(str(img_path))
    if img is None:
        return 0

    bboxes, cls_ids = [], []
    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cls_ids.append(int(parts[0]))
                bboxes.append([float(p) for p in parts[1:]])
    if not bboxes:
        return 0

    written = 0
    for i in range(n):
        aug_img = img.copy()
        aug_bb  = [list(b) for b in bboxes]
        aug_cls = list(cls_ids)

        if pipeline is not None:
            try:
                out     = pipeline(image=aug_img, bboxes=aug_bb,
                                   class_labels=aug_cls)
                aug_img = out["image"]
                aug_bb  = [list(b) for b in out["bboxes"]]
                aug_cls = out["class_labels"]
            except Exception:
                pass

        if random.random() < night_prob:
            aug_img = (to_thermal(aug_img)
                       if random.random() < 0.4
                       else to_night_ir(aug_img))

        if not aug_bb:
            continue

        fname = f"{img_path.stem}_aug{i:03d}.jpg"
        cv2.imwrite(str(out_img / fname), aug_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        lbl_out = out_lbl / f"{img_path.stem}_aug{i:03d}.txt"
        with open(lbl_out, "w") as f:
            for cid, bb in zip(aug_cls, aug_bb):
                f.write(f"{cid} {bb[0]:.6f} {bb[1]:.6f} "
                        f"{bb[2]:.6f} {bb[3]:.6f}\n")
        written += 1
    return written


# ══════════════════════════════════════════════════════════════════
# 8.  BALANCE + STRATIFIED SPLIT
# ══════════════════════════════════════════════════════════════════

def balance_and_split(
    raw_root:  Path,
    dirs:      Dict[str, Path],
    pipeline,
    ratios:    Tuple[float, float, float] = (0.80, 0.10, 0.10),
):
    print("\n── Balancing + splitting ──────────────────────────────────")

    # Collect all (image, label) pairs from raw/
    all_pairs: List[Tuple[Path, Path]] = []
    for source_dir in raw_root.iterdir():
        if not source_dir.is_dir():
            continue
        for sp_dir in source_dir.iterdir():
            if not sp_dir.is_dir():
                continue
            for img_p in sp_dir.glob("*.jpg"):
                lbl_p = img_p.with_suffix(".txt")
                all_pairs.append((img_p, lbl_p))

    print(f"  Raw pairs found: {len(all_pairs):,}")

    # Copy originals to work dir
    work_img = dirs["work_img"]
    work_lbl = dirs["work_lbl"]

    print("  Copying to work dir ...")
    for img_p, lbl_p in tqdm(all_pairs, desc="Copy", ncols=88):
        dst_i = work_img / img_p.name
        dst_l = work_lbl / lbl_p.name
        if not dst_i.exists():
            shutil.copy2(img_p, dst_i)
        if lbl_p.exists() and not dst_l.exists():
            shutil.copy2(lbl_p, dst_l)

    # Group by primary class
    cls_groups: Dict[int, List[Tuple[Path, Path]]] = defaultdict(list)
    for img_p, lbl_p in all_pairs:
        lbl_file = work_lbl / lbl_p.name
        if not lbl_file.exists():
            continue
        lines = [l.strip().split() for l in lbl_file.read_text().splitlines()
                 if len(l.strip().split()) == 5]
        if lines:
            cls_groups[int(lines[0][0])].append(
                (work_img / img_p.name, lbl_file)
            )

    # Oversample underrepresented classes
    print("  Oversampling rare/uncommon classes ...")
    for class_id, pairs in tqdm(cls_groups.items(),
                                desc="Oversample", ncols=88):
        tier    = ID_TO_TIER.get(class_id, "uncommon")
        target  = TARGETS[tier]
        current = len(pairs)
        if current >= target:
            continue

        shortage  = target - current
        n_per_img = max(1, shortage // max(len(pairs), 1)) + 1
        generated = 0

        for img_p, lbl_p in (pairs * (n_per_img + 2)):
            if generated >= shortage:
                break
            generated += augment_image(
                img_p, lbl_p, work_img, work_lbl, pipeline, n=1
            )

    # Undersample overrepresented classes
    print("  Undersampling dominant classes ...")
    for class_id, pairs in cls_groups.items():
        tier    = ID_TO_TIER.get(class_id, "uncommon")
        target  = TARGETS[tier] * 2
        if len(pairs) <= target:
            continue

        # Keep images with smallest bboxes (hardest examples)
        scored = []
        for img_p, lbl_p in pairs:
            lines  = [l.split() for l in lbl_p.read_text().splitlines()
                      if len(l.split()) == 5]
            areas  = [float(l[3]) * float(l[4]) for l in lines
                      if int(l[0]) == class_id]
            avg_a  = sum(areas) / max(len(areas), 1)
            scored.append((avg_a, img_p, lbl_p))

        scored.sort(key=lambda x: x[0])
        for _, img_p, lbl_p in scored[target:]:
            img_p.unlink(missing_ok=True)
            lbl_p.unlink(missing_ok=True)

    # Stratified 80/10/10 split
    print("  Splitting into train / val / test ...")
    all_imgs = sorted(work_img.glob("*.jpg"))

    cls_img_groups: Dict[int, List[Path]] = defaultdict(list)
    for img_p in all_imgs:
        lbl_p = work_lbl / img_p.with_suffix(".txt").name
        if not lbl_p.exists():
            continue
        lines = [l.strip().split() for l in lbl_p.read_text().splitlines()
                 if len(l.strip().split()) == 5]
        if lines:
            cls_img_groups[int(lines[0][0])].append(img_p)

    train_imgs, val_imgs, test_imgs = [], [], []
    for cid, imgs in cls_img_groups.items():
        random.shuffle(imgs)
        n  = len(imgs)
        t1 = max(1, int(n * ratios[0]))
        t2 = max(t1 + 1, int(n * (ratios[0] + ratios[1])))
        train_imgs.extend(imgs[:t1])
        val_imgs.extend(imgs[t1:t2])
        test_imgs.extend(imgs[t2:])

    def copy_split(img_list, img_dir, lbl_dir, label):
        for img_p in tqdm(img_list, desc=f"→ {label}", ncols=88):
            lbl_p = work_lbl / img_p.with_suffix(".txt").name
            shutil.copy2(img_p, img_dir / img_p.name)
            if lbl_p.exists():
                shutil.copy2(lbl_p, lbl_dir / lbl_p.name)

    copy_split(train_imgs, dirs["img_train"], dirs["lbl_train"], "train")
    copy_split(val_imgs,   dirs["img_val"],   dirs["lbl_val"],   "val")
    copy_split(test_imgs,  dirs["img_test"],  dirs["lbl_test"],  "test")

    print(f"  Train : {len(train_imgs):>8,}")
    print(f"  Val   : {len(val_imgs):>8,}")
    print(f"  Test  : {len(test_imgs):>8,}")
    print(f"  Total : {len(train_imgs)+len(val_imgs)+len(test_imgs):>8,}")


# ══════════════════════════════════════════════════════════════════
# 9.  DATASET YAML
# ══════════════════════════════════════════════════════════════════

def write_dataset_yaml(data_dir: Path):
    yaml_path = data_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump({
            "path":  str(data_dir.resolve()),
            "train": "images/train",
            "val":   "images/val",
            "test":  "images/test",
            "nc":    len(CLASS_NAMES),
            "names": CLASS_NAMES,
        }, f, default_flow_style=False, allow_unicode=True)
    print(f"\n  dataset.yaml → {yaml_path}")


# ══════════════════════════════════════════════════════════════════
# 10.  FINAL REPORT
# ══════════════════════════════════════════════════════════════════

def print_report(data_dir: Path):
    class_counts: Counter = Counter()
    split_counts: Counter = Counter()

    for split in ["train", "val", "test"]:
        lbl_dir = data_dir / "labels" / split
        imgs    = list((data_dir / "images" / split).glob("*.jpg"))
        split_counts[split] = len(imgs)
        for lbl in lbl_dir.glob("*.txt"):
            for line in lbl.read_text().splitlines():
                parts = line.strip().split()
                if parts:
                    class_counts[int(parts[0])] += 1

    print(f"\n{'='*62}")
    print(f"  DATASET READY — wildlife-cv-project")
    print(f"{'='*62}")
    print(f"  Train  : {split_counts['train']:>8,} images")
    print(f"  Val    : {split_counts['val']:>8,} images")
    print(f"  Test   : {split_counts['test']:>8,} images")
    print(f"  Total  : {sum(split_counts.values()):>8,} images")
    print(f"  Classes: {len(class_counts):>8} / {len(CLASS_NAMES)}")
    print(f"\n  Per-class annotations:")
    for cid in sorted(class_counts.keys()):
        name = ID_TO_NAME.get(cid, f"class_{cid}")
        cnt  = class_counts[cid]
        bar  = "█" * min(cnt // 30, 32)
        tier = ID_TO_TIER.get(cid, "?")
        icon = {"common": "●", "uncommon": "◑", "rare": "○"}.get(tier, "?")
        print(f"  {icon} [{cid:3d}] {name:35s} {cnt:5d}  {bar}")

    print(f"\n  ── Next step: train your model ──")
    print(f"  yolo detect train \\")
    print(f"    data={data_dir}/dataset.yaml \\")
    print(f"    model=yolov8s.pt \\")
    print(f"    epochs=100 imgsz=640 batch=8")
    print(f"\n  Or use your existing training script:")
    print(f"  python scripts/train_yolo_detector.py")
    print(f"{'='*62}\n")


# ══════════════════════════════════════════════════════════════════
# 11.  ENTRY POINT
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Wildlife dataset downloader — wildlife-cv-project\n"
            "Downloads iNaturalist + LILA BC + Open Images into data/"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="Root data directory (default: data/)",
    )
    parser.add_argument(
        "--source",
        choices=["all", "inaturalist", "lila", "openimages"],
        default="all",
        help="Which source(s) to download",
    )
    parser.add_argument(
        "--per-species", type=int, default=300,
        help="Images to download per species per source (default: 300)",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip downloading — only balance + augment + split existing raw/",
    )
    parser.add_argument(
        "--skip-balance", action="store_true",
        help="Download only — skip balancing and splitting",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir).resolve()
    dirs     = setup_dirs(data_dir)

    print(f"""
╔══════════════════════════════════════════════════════════╗
║    Wildlife Dataset Collector — wildlife-cv-project      ║
║    iNaturalist + LILA BC + Open Images                   ║
╠══════════════════════════════════════════════════════════╣
║  Output dir  : {str(data_dir)[:43]:<43}║
║  Source      : {args.source:<43}║
║  Per-species : {args.per_species:<43}║
║  Species     : {len(CLASS_NAMES):<43}║
╚══════════════════════════════════════════════════════════╝
""")

    cache    = load_cache(dirs["cache"])
    pipeline = build_pipeline()

    # ── Download ──────────────────────────────────────────────────
    if not args.skip_download:
        if args.source in ("all", "inaturalist"):
            download_inaturalist(
                dirs["raw_inat"], cache, dirs["cache"],
                per_species=args.per_species,
            )
        if args.source in ("all", "lila"):
            download_lila_bc(
                dirs["raw_lila"], cache, dirs["cache"],
                per_species=args.per_species,
            )
        if args.source in ("all", "openimages"):
            download_openimages(
                dirs["raw_oi"], cache, dirs["cache"],
                per_class=args.per_species,
            )

    # ── Balance + split ───────────────────────────────────────────
    if not args.skip_balance:
        balance_and_split(
            raw_root=data_dir / "raw",
            dirs=dirs,
            pipeline=pipeline,
        )
        write_dataset_yaml(data_dir)

    print_report(data_dir)


if __name__ == "__main__":
    main()
