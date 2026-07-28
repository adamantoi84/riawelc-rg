"""
Leakage Detection for the Original RIAWELC Patch-Level Split
================================================================

Paper: "Revisiting RIAWELC: Radiograph-Level Auditing Reveals Data
Leakage and Class-Selective Domain Shift in Weld Defect Classification"

IMPORTANT PROVENANCE NOTE
--------------------------
This script is a clean-room reconstruction of the leakage-detection
methodology described in Sections 3.2-3.3 of the paper. It was written
from the paper's own methodology description, not recovered from the
original analysis script. Before treating this as the canonical
leakage-detection code for the repository, run it against the original
RIAWELC release (patch-level training/validation/testing folders, prior
to any radiograph-level reorganization) and confirm it reproduces the
"Before Correction" numbers in Table 3:

    Duplicate hash overlap (Train-Test):  2,443 identical files
                                           (100% of the original test set)
    Train-Test radiograph ID overlap:     28
    Train-Val radiograph ID overlap:      27
    Val-Test radiograph ID overlap:       27

If your run reproduces these exact numbers, this script is a faithful
stand-in for whatever process originally produced them and can be used
as-is. If any number differs, do not silently accept this script's
output as authoritative -- the discrepancy needs to be understood
before this is treated as the leakage-detection reference for the
repository.

Methodology (Sections 3.2-3.3)
--------------------------------
1. Radiograph ID extraction: the radiograph ID is the filename prefix
   before the first underscore, e.g. "RRT-30R_Img1_A80_S1__9__58_.png"
   -> "RRT-30R", and "bam5_Img1_A80_S2__4__21_.png" -> "bam5".
2. Duplicate-level leakage: MD5 hash every image file across the
   original training, validation, and testing subsets; any hash that
   appears in more than one subset is a byte-identical duplicate.
3. Radiograph-level leakage: group files by radiograph ID; any ID that
   appears in more than one subset constitutes radiograph-level leakage,
   independent of whether the individual files are byte-identical.

Usage
-----
    python leakage_detection.py \\
        --train /path/to/original_riawelc/training \\
        --val   /path/to/original_riawelc/validation \\
        --test  /path/to/original_riawelc/testing

Expects each of --train/--val/--test to be a directory containing one
subfolder per class (crack, lack_of_penetration, no_defect, porosity),
matching the original RIAWELC release layout.
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def get_radiograph_id(filename: str) -> str:
    """Radiograph ID = filename prefix before the first underscore."""
    return filename.split("_")[0]


def md5_of_file(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def scan_subset(root: Path):
    """Return dict: filename -> {radiograph_id, md5, path} for one subset."""
    records = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            records[path.name] = {
                "radiograph_id": get_radiograph_id(path.name),
                "md5": md5_of_file(path),
                "path": str(path),
            }
    return records


def duplicate_hash_overlap(subset_a: dict, subset_b: dict, name_a: str, name_b: str):
    """Files in subset_b whose MD5 also appears in subset_a."""
    hashes_a = {rec["md5"] for rec in subset_a.values()}
    dupes = [fname for fname, rec in subset_b.items() if rec["md5"] in hashes_a]
    print(f"Duplicate hash overlap ({name_a}-{name_b}): "
          f"{len(dupes)} files in {name_b} are byte-identical to files in {name_a} "
          f"({len(dupes) / max(len(subset_b), 1):.1%} of {name_b})")
    return dupes


def radiograph_id_overlap(subset_a: dict, subset_b: dict, name_a: str, name_b: str):
    ids_a = {rec["radiograph_id"] for rec in subset_a.values()}
    ids_b = {rec["radiograph_id"] for rec in subset_b.values()}
    shared = ids_a & ids_b
    print(f"{name_a}-{name_b} radiograph ID overlap: {len(shared)}")
    return shared


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    args = parser.parse_args()

    print("Scanning subsets (computing MD5 for every file)...")
    train = scan_subset(args.train)
    val = scan_subset(args.val)
    test = scan_subset(args.test)
    print(f"  training:   {len(train)} files, "
          f"{len({r['radiograph_id'] for r in train.values()})} radiograph IDs")
    print(f"  validation: {len(val)} files, "
          f"{len({r['radiograph_id'] for r in val.values()})} radiograph IDs")
    print(f"  testing:    {len(test)} files, "
          f"{len({r['radiograph_id'] for r in test.values()})} radiograph IDs")

    print()
    print("=" * 72)
    print("DUPLICATE-LEVEL LEAKAGE (MD5 hash overlap)")
    print("=" * 72)
    duplicate_hash_overlap(train, test, "Train", "Test")
    duplicate_hash_overlap(train, val, "Train", "Val")
    duplicate_hash_overlap(val, test, "Val", "Test")

    print()
    print("=" * 72)
    print("RADIOGRAPH-LEVEL LEAKAGE (shared radiograph ID across subsets)")
    print("=" * 72)
    radiograph_id_overlap(train, test, "Train", "Test")
    radiograph_id_overlap(train, val, "Train", "Val")
    radiograph_id_overlap(val, test, "Val", "Test")

    print()
    print("Expected (Table 3, 'Before Correction'): "
          "2,443 duplicate files (Train-Test); "
          "radiograph ID overlap 28 (Train-Test) / 27 (Train-Val) / 27 (Val-Test).")
    print("If your numbers above do not match, see the provenance note "
          "at the top of this script before treating this run as final.")


if __name__ == "__main__":
    main()
