import sys
from pathlib import Path

import torch

from data.kits23_dataset import KiTS23Dataset
from load_split import load_case_list
from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import (
    create_mednext_v1,
)


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT.parent
    / "2-step-segmentation-kidney-tumor-and-cyst"
    / "data"
    / "KiTS23"
)

VAL_SPLIT = PROJECT_ROOT / "configs" / "val_cases.txt"

CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "mednext_s"
    / "best_model.pth"
)


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# Validation cases
# ============================================================

val_cases = load_case_list(VAL_SPLIT)

print(f"Validation cases: {len(val_cases)}")


# ============================================================
# Dataset
# ============================================================

dataset = KiTS23Dataset(
    data_root=DATA_ROOT,
    patch_size=(32, 128, 128),
    cases=val_cases,
    sampling_mode="cyst",
)


# ============================================================
# Model
# ============================================================

model = create_mednext_v1(
    num_input_channels=1,
    num_classes=4,
    model_id="S",
    kernel_size=3,
    deep_supervision=False,
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    model.load_state_dict(checkpoint)

model = model.to(device)
model.eval()


# ============================================================
# Inspect several validation patches
# ============================================================

with torch.no_grad():

    num_samples = 100

    total_intersection = {
        1: 0,
        2: 0,
        3: 0,
    }

    total_prediction = {
        1: 0,
        2: 0,
        3: 0,
    }

    total_target = {
        1: 0,
        2: 0,
        3: 0,
    }

    total_tp = {
        1: 0,
        2: 0,
        3: 0,
    }

    total_fp = {
        1: 0,
        2: 0,
        3: 0,
    }

    total_fn = {
        1: 0,
        2: 0,
        3: 0,
    }

    print()
    print("=" * 60)
    print(f"Evaluating {num_samples} cyst-centered patches")
    print("=" * 60)

    for index in range(num_samples):

        sample = dataset[index]

        image = sample["image"]
        target = sample["label"]
        case = sample["case"]

        image = image.unsqueeze(0).to(device)
        target = target.to(device)

        output = model(image)

        prediction = torch.argmax(
            output,
            dim=1,
        )[0]

        for class_index in [1, 2, 3]:

            pred_class = prediction == class_index
            target_class = target == class_index

            intersection = (
                pred_class & target_class
            ).sum().item()

            pred_count = pred_class.sum().item()
            target_count = target_class.sum().item()

            tp = intersection

            fp = (
                pred_class & ~target_class
            ).sum().item()

            fn = (
                ~pred_class & target_class
            ).sum().item()

            total_intersection[class_index] += intersection
            total_prediction[class_index] += pred_count
            total_target[class_index] += target_count

            total_tp[class_index] += tp
            total_fp[class_index] += fp
            total_fn[class_index] += fn

    print()
    print("=" * 60)
    print("AGGREGATED RESULTS")
    print("=" * 60)

    for class_index, class_name in [
        (1, "Kidney"),
        (2, "Tumor"),
        (3, "Cyst"),
    ]:

        intersection = total_intersection[class_index]
        prediction_count = total_prediction[class_index]
        target_count = total_target[class_index]

        dice = (
            2.0 * intersection
            / (
                prediction_count
                + target_count
            )
            if (
                prediction_count
                + target_count
            ) > 0
            else 1.0
        )

        precision = (
            total_tp[class_index]
            / (
                total_tp[class_index]
                + total_fp[class_index]
            )
            if (
                total_tp[class_index]
                + total_fp[class_index]
            ) > 0
            else 0.0
        )

        recall = (
            total_tp[class_index]
            / (
                total_tp[class_index]
                + total_fn[class_index]
            )
            if (
                total_tp[class_index]
                + total_fn[class_index]
            ) > 0
            else 0.0
        )

        print()
        print(class_name)

        print(
            f"  Ground truth voxels: "
            f"{target_count:,}"
        )

        print(
            f"  Predicted voxels:    "
            f"{prediction_count:,}"
        )

        print(
            f"  True positives:      "
            f"{total_tp[class_index]:,}"
        )

        print(
            f"  False positives:     "
            f"{total_fp[class_index]:,}"
        )

        print(
            f"  False negatives:     "
            f"{total_fn[class_index]:,}"
        )

        print(
            f"  Dice:                "
            f"{dice:.4f}"
        )

        print(
            f"  Precision:           "
            f"{precision:.4f}"
        )

        print(
            f"  Recall:              "
            f"{recall:.4f}"
        )