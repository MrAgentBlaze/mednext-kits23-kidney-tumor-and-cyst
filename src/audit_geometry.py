import csv
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from load_split import load_case_list


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = Path(
    r"D:\Brian Lala\Research"
    r"\2-step-segmentation-kidney-tumor-and-cyst"
    r"\data\KiTS23"
)

TRAIN_SPLIT = PROJECT_ROOT / "configs" / "train_cases.txt"
VAL_SPLIT = PROJECT_ROOT / "configs" / "val_cases.txt"

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "geometry_audit.csv"


# --------------------------------------------------
# Load cases
# --------------------------------------------------

train_cases = load_case_list(TRAIN_SPLIT)
val_cases = load_case_list(VAL_SPLIT)

all_cases = [
    (case, "train") for case in train_cases
] + [
    (case, "validation") for case in val_cases
]

print(f"Training cases:   {len(train_cases)}")
print(f"Validation cases: {len(val_cases)}")
print(f"Total cases:      {len(all_cases)}")

overlap = set(train_cases) & set(val_cases)
print(f"Split overlap:    {len(overlap)}")

if overlap:
    raise RuntimeError(f"Data leakage detected: {sorted(overlap)}")


# --------------------------------------------------
# Audit
# --------------------------------------------------

records = []
spacing_counts = Counter()
orientation_counts = Counter()

shape_mismatches = []
affine_mismatches = []
invalid_labels = []

for index, (case_id, split) in enumerate(all_cases, 1):

    case_dir = DATA_ROOT / case_id

    image_path = case_dir / "imaging.nii.gz"
    label_path = case_dir / "segmentation.nii.gz"

    if not image_path.exists() or not label_path.exists():
        print(f"[MISSING] {case_id}")
        continue

    image_nii = nib.load(str(image_path))
    label_nii = nib.load(str(label_path))

    image_shape = image_nii.shape
    label_shape = label_nii.shape

    image_spacing = image_nii.header.get_zooms()[:3]
    label_spacing = label_nii.header.get_zooms()[:3]

    image_orientation = "".join(
        nib.aff2axcodes(image_nii.affine)
    )

    label_orientation = "".join(
        nib.aff2axcodes(label_nii.affine)
    )

    same_shape = image_shape == label_shape

    same_affine = np.allclose(
        image_nii.affine,
        label_nii.affine,
        atol=1e-4,
    )

    if not same_shape:
        shape_mismatches.append(case_id)

    if not same_affine:
        affine_mismatches.append(case_id)

    label = np.asarray(
        label_nii.dataobj,
        dtype=np.int16,
    )

    labels, counts = np.unique(
        label,
        return_counts=True,
    )

    label_counts = {
        int(k): int(v)
        for k, v in zip(labels, counts)
    }

    unexpected = set(label_counts) - {0, 1, 2, 3}

    if unexpected:
        invalid_labels.append(
            (case_id, sorted(unexpected))
        )

    spacing_key = tuple(
        round(float(x), 4)
        for x in image_spacing
    )

    spacing_counts[spacing_key] += 1
    orientation_counts[image_orientation] += 1

    records.append({
        "case": case_id,
        "split": split,
        "shape": str(image_shape),
        "spacing": str(spacing_key),
        "orientation": image_orientation,
        "label_shape_matches": same_shape,
        "label_affine_matches": same_affine,
        "kidney_voxels": label_counts.get(1, 0),
        "tumor_voxels": label_counts.get(2, 0),
        "cyst_voxels": label_counts.get(3, 0),
    })

    if index % 25 == 0:
        print(f"Audited {index}/{len(all_cases)} cases")


# --------------------------------------------------
# Save CSV
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

if records:
    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys(),
        )

        writer.writeheader()
        writer.writerows(records)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("GEOMETRY AUDIT SUMMARY")
print("=" * 60)

print(f"Successfully audited: {len(records)}")

print("\nVoxel spacing distribution:")

for spacing, count in spacing_counts.most_common():
    print(f"  {spacing}: {count} cases")

print("\nOrientation distribution:")

for orientation, count in orientation_counts.most_common():
    print(f"  {orientation}: {count} cases")

print("\nImage-label shape mismatches:")
print(f"  {len(shape_mismatches)}")

print("\nImage-label affine mismatches:")
print(f"  {len(affine_mismatches)}")

print("\nUnexpected label values:")
print(f"  {len(invalid_labels)}")

if shape_mismatches:
    print("  Cases:", shape_mismatches[:20])

if affine_mismatches:
    print("  Cases:", affine_mismatches[:20])

if invalid_labels:
    print("  Examples:", invalid_labels[:20])

print(f"\nCSV saved to: {OUTPUT_PATH}")