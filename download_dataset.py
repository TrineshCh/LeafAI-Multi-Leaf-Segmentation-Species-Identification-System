"""
Download real medicinal leaf images from multiple Mendeley datasets.
Each dataset exposes different species through its public API.
"""
import os
import json
import urllib.request
import time
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "classes")
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

# Multiple Mendeley leaf datasets with their species mappings
DATASETS = [
    {
        "id": "nnytj2v3n5",
        "name": "Medicinal Leaf Dataset",
        "species_map": {
            "AG-S": "Santalum_Album",
            "AH-S": "Muntingia_Calabura",
        }
    },
    {
        "id": "5tz79rtd39",
        "name": "Medicinal Leaf Dataset 2",
        "species_map": {}  # Will be auto-assigned
    },
]

# Additional: Download from Mendeley dataset dtvbwrhznz (MED117)
EXTRA_DATASETS = [
    {"id": "dtvbwrhznz", "name": "MED117 Medicinal Plants"},
]


def fetch_unique_files(dataset_id):
    """Fetch all unique files from a Mendeley dataset."""
    url = f"https://data.mendeley.com/api/datasets/{dataset_id}/files?limit=100"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as resp:
            files = json.load(resp)
        # Deduplicate
        seen = {}
        for f in files:
            seen[f["id"]] = f
        return list(seen.values())
    except Exception as e:
        print(f"  Error fetching {dataset_id}: {e}")
        return []


def download_file(url, filepath):
    """Download a single file."""
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        with open(filepath, "wb") as out:
            out.write(resp.read())


def group_files(files):
    """Group files by filename prefix."""
    groups = defaultdict(list)
    for f in files:
        name = f["filename"]
        # Handle various naming patterns
        base = os.path.splitext(name)[0]
        if "-" in base:
            parts = base.rsplit("-", 1)
            try:
                int(parts[-1])
                prefix = parts[0]
            except ValueError:
                prefix = base
        elif "_" in base:
            parts = base.rsplit("_", 1)
            try:
                int(parts[-1])
                prefix = parts[0]
            except ValueError:
                prefix = base
        else:
            prefix = base.rstrip("0123456789") or base
        groups[prefix].append(f)
    return groups


def download_all():
    """Download from all configured datasets."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Clean old synthetic data
    for item in ["Tulsi", "Neem", "Mint", "Aloe_Vera", "Curry_Leaf"]:
        old = os.path.join(OUTPUT_DIR, item)
        if os.path.isdir(old):
            import shutil
            shutil.rmtree(old)

    total_downloaded = 0
    all_datasets = DATASETS + EXTRA_DATASETS

    for ds_info in all_datasets:
        did = ds_info["id"]
        print(f"\n{'='*50}")
        print(f"Dataset: {ds_info['name']} ({did})")
        print(f"{'='*50}")

        files = fetch_unique_files(did)
        if not files:
            continue

        groups = group_files(files)
        species_map = ds_info.get("species_map", {})

        print(f"Found {len(files)} unique files in {len(groups)} groups:")
        for prefix in sorted(groups.keys()):
            readable = species_map.get(prefix, prefix)
            print(f"  {prefix} ({readable}): {len(groups[prefix])} images")

        # Download each group
        class_idx = 0
        for prefix in sorted(groups.keys()):
            readable = species_map.get(prefix, f"Species_{did[:4]}_{prefix}")
            readable = readable.replace(" ", "_").replace("/", "-")
            species_dir = os.path.join(OUTPUT_DIR, readable)
            os.makedirs(species_dir, exist_ok=True)

            file_list = groups[prefix]
            # Only download image files
            file_list = [f for f in file_list
                        if f["filename"].lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]

            if not file_list:
                continue

            print(f"\n  Downloading {len(file_list)} images -> {readable}/")

            for i, f in enumerate(file_list):
                filepath = os.path.join(species_dir, f["filename"])
                if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
                    continue

                try:
                    download_file(f["content_details"]["download_url"], filepath)
                    total_downloaded += 1
                except Exception as e:
                    print(f"    Failed: {f['filename']}: {e}")

                if (i + 1) % 20 == 0 or i == len(file_list) - 1:
                    print(f"    Progress: {i + 1}/{len(file_list)}")

            class_idx += 1

    # Print final summary
    print(f"\n{'='*50}")
    print(f"DOWNLOAD COMPLETE - {total_downloaded} new images")
    print(f"{'='*50}")
    print(f"\nDataset location: {OUTPUT_DIR}")
    print("\nClass summary:")
    total_images = 0
    for cls in sorted(os.listdir(OUTPUT_DIR)):
        cls_path = os.path.join(OUTPUT_DIR, cls)
        if os.path.isdir(cls_path):
            count = len([f for f in os.listdir(cls_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            if count > 0:
                print(f"  {cls}: {count} images")
                total_images += count
    print(f"\nTotal: {total_images} images")


if __name__ == "__main__":
    download_all()
