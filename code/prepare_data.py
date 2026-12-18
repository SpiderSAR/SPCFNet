"""Prepare a local MCST-Flood partition and training-only normalization."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from secrets import SystemRandom

import numpy as np
import rasterio
from tqdm import tqdm

SPLITS = ("train", "valid", "test")
# Aggregate counts for a new partition with the same regional composition.
COUNTS = {
    "Hebei": (82, 26, 30),
    "Henan": (102, 30, 38),
    "Hunan": (129, 41, 54),
    "Jiangxi": (106, 47, 33),
    "Pakistan": (824, 270, 261),
}
SOURCES = {"opt": ("pre_Opt", 4), "sar_pre": ("pre_SAR", 2), "sar_post": ("post_SAR", 2)}


def inventory(root):
    folders = ["labels"] + [folder for folder, _ in SOURCES.values()]
    names = None
    for folder in folders:
        directory = root / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files = {f.name for f in directory.glob("*.tif") if f.is_file()}
        if len(files) != 2073 or (names is not None and files != names):
            raise ValueError(f"Expected the same 2,073 TIFF names in every folder. Check {folder}.")
        names = files
    return names


def make_partition(names):
    groups = {key: [] for key in SPLITS}
    generator = SystemRandom()
    for region, counts in COUNTS.items():
        pool = sorted(name for name in names if name.startswith(region + "_"))
        if len(pool) != sum(counts):
            raise ValueError(f"Unexpected sample count for {region}.")
        generator.shuffle(pool)
        start = 0
        for key, count in zip(SPLITS, counts):
            groups[key].extend(pool[start:start + count])
            start += count
    return groups


def read_splits(root, names=None):
    root = Path(root)
    table = root / "splits.csv"
    if not table.is_file():
        raise FileNotFoundError("Run prepare_data.py --data-root DATA_DIR before training or testing.")
    if names is None:
        names = inventory(root)
    groups = {key: [] for key in SPLITS}
    seen = set()
    with table.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["filename", "split"]:
            raise ValueError("Expected columns filename,split in the local CSV.")
        for row in reader:
            name, key = row["filename"], row["split"]
            if name not in names or name in seen or key not in groups or None in row:
                raise ValueError(f"Invalid or duplicate assignment on line {reader.line_num}.")
            groups[key].append(name)
            seen.add(name)
    if seen != names or not all(groups.values()):
        raise ValueError("Use each sample exactly once and keep all three subsets nonempty.")
    return {key: sorted(values) for key, values in groups.items()}


def fingerprint(groups):
    canonical = json.dumps(groups, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def measure(root, train):
    stats = {}
    for key, (folder, bands) in SOURCES.items():
        total = np.zeros(bands, dtype=np.float64)
        squares = np.zeros_like(total)
        pixels = 0
        for name in tqdm(train, desc=f"Training statistics for {folder}", unit="tile"):
            with rasterio.open(root / folder / name) as src:
                data = src.read(out_dtype="float64")
            if data.shape != (bands, 256, 256) or not np.isfinite(data).all():
                raise ValueError(f"Invalid training raster in {folder}/{name}.")
            total += data.sum(axis=(1, 2))
            squares += (data * data).sum(axis=(1, 2))
            pixels += data.shape[1] * data.shape[2]
        mean = total / pixels
        variance = squares / pixels - mean**2
        if not np.all(variance > 0):
            raise ValueError(f"Check constant or invalid bands in {folder}.")
        stats[key + "_mean"] = mean.tolist()
        stats[key + "_std"] = np.sqrt(variance).tolist()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root
    names = inventory(root)
    table = root / "splits.csv"
    if not table.exists():
        groups = make_partition(names)
        with table.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "split"])
            for key in SPLITS:
                writer.writerows((name, key) for name in sorted(groups[key]))
        print("Created a new local partition. Retain it for subsequent runs.")
    else:
        print("Reusing the existing local partition.")
    groups = read_splits(root, names)
    print({key: len(group) for key, group in groups.items()})
    settings = {"split_id": fingerprint(groups), "normalization": measure(root, groups["train"])}
    target = root / "spcfnet_normalization.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_text(json.dumps(settings, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(target)
    print(f"Saved training statistics to {target}")


if __name__ == "__main__":
    main()

