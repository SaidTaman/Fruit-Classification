# Prepare the Kaggle "Fruit Ripeness" dataset for train.py
#
# It walks through the downloaded folder (Train and Test together), finds the
# fruit name and the ripeness stage from the folder names, and copies up to
# PER_CLASS images of each class into:  dataset/<fruit>_<ripeness>/
# (train.py then splits them into train / validation / test).
#
# Usage (example):
#   python prepare_dataset.py "C:\Users\You\Downloads\archive"
#   python prepare_dataset.py "C:\Users\You\Downloads\archive" --per_class 100
#   python prepare_dataset.py "C:\Users\You\Downloads\archive" --fruits apple banana mango orange tomato

import os
import sys
import shutil
import random
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("source", help="folder that contains the downloaded dataset (Train and Test)")
parser.add_argument("--per_class", type=int, default=100, help="max images per class")
parser.add_argument("--fruits", nargs="+", default=["apple", "banana", "mango", "orange"])
parser.add_argument("--out", default="dataset")
args = parser.parse_args()

random.seed(42)
IMG_EXT = (".jpg", ".jpeg", ".png")


def find_fruit(parts):
    for part in parts:
        for fruit in args.fruits:
            if fruit in part:
                return fruit
    return None


def find_ripeness(parts):
    for part in parts:
        if "unripe" in part:
            return "unripe"
        if "overripe" in part or "overipe" in part:   # also the typo "Overipe"
            return "overripe"
        if "ripe" in part:
            return "ripe"
    return None


# 1. Collect the image paths for each class
# The fruit and the ripeness can be in the folder names or in the file name
# (for example Train/Ripe/apple_ripe_001.png), so both are checked.
found = {}
for root, dirs, files in os.walk(args.source):
    rel = os.path.relpath(root, args.source).lower()
    dir_parts = rel.replace("\\", "/").split("/")
    for f in files:
        if not f.lower().endswith(IMG_EXT):
            continue
        parts = dir_parts + [f.lower()]
        fruit = find_fruit(parts)
        ripeness = find_ripeness(parts)
        if fruit is None or ripeness is None:
            continue
        found.setdefault(f"{fruit}_{ripeness}", []).append(os.path.join(root, f))

if not found:
    print("No images found. Check the folder path and the --fruits names.")
    sys.exit(1)

# 2. Copy up to per_class images of each class
if os.path.exists(args.out):
    shutil.rmtree(args.out)

print(f"{'Class':20s} found  copied")
for name in sorted(found):
    paths = found[name]
    random.shuffle(paths)
    chosen = paths[: args.per_class]
    dst = os.path.join(args.out, name)
    os.makedirs(dst)
    for i, p in enumerate(chosen):
        ext = os.path.splitext(p)[1].lower()
        shutil.copy2(p, os.path.join(dst, f"{i:04d}{ext}"))
    print(f"{name:20s} {len(paths):5d}  {len(chosen):5d}")
    if len(chosen) < 10:
        print(f"   WARNING: {name} has fewer than 10 images")

expected = len(args.fruits) * 3
print(f"\nClasses found: {len(found)} (expected {expected})")