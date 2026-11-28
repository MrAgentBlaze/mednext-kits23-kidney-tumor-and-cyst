from pathlib import Path

import numpy as np
import torch


from inference_3d import (
    DATA_ROOT,
    PATCH_SIZE,
    DEVICE,
    load_case,
    normalize_ct,
    predict_volume,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VAL_SPLIT = PROJECT_ROOT / "configs" / "val_cases.txt"

CLASS_NAMES = {
    1: "Kidney",
    2: "Tumor",
    3: "Cyst",
}


# ============================================================
# Load validation case list
# ============================================================

def load_validation_cases():

    if not VAL_SPLIT.exists():
        raise FileNotFoundError(
            f"Validation split not found: {VAL_SPLIT}"
        )

    cases = [
        line.strip()
        for line in VAL_SPLIT.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if not cases:
        raise ValueError(
            "Validation split is empty."
        )

    return cases


# ============================================================
# Per-class metrics
# ============================================================

def calculate_class_metrics(prediction, target):

    results = {}

    for class_index, class_name in CLASS_NAMES.items():

        pred_mask = prediction == class_index
        true_mask = target == class_index

        pred_count = int(pred_mask.sum())
        true_count = int(true_mask.sum())

        intersection = int(
            np.logical_and(
                pred_mask,
                true_mask,
            ).sum()
        )

        if true_count == 0:
            dice = None
        else:
            dice = (
                2.0 * intersection
            ) / (
                pred_count + true_count
            ) if (pred_count + true_count) > 0 else 0.0

        results[class_name] = {
            "dice": dice,
            "ground_truth_voxels": true_count,
            "predicted_voxels": pred_count,
            "intersection": intersection,
        }

    return results

# ============================================================
# Evaluate one complete patient volume
# ============================================================

def evaluate_case(model, case_id):

    image, target, _ = load_case(
        case_id,
        data_root=DATA_ROOT,
    )

    image = normalize_ct(image)

    prediction = predict_volume(
        model=model,
        image=image,
        patch_size=PATCH_SIZE,
        device=DEVICE,
    )

    if prediction.shape != target.shape:
        raise ValueError(
            f"{case_id}: prediction-target shape mismatch: "
            f"{prediction.shape} vs {target.shape}"
        )

    return calculate_class_metrics(
        prediction,
        target,
    )


# ============================================================
# Evaluate the complete validation split
# ============================================================

def evaluate_full_validation(model):

    val_cases = load_validation_cases()

    model.eval()

    patient_results = {}

    for index, case_id in enumerate(val_cases, start=1):

        print(
            f"[{index}/{len(val_cases)}] "
            f"Evaluating {case_id}...",
            flush=True,
        )

        with torch.inference_mode():

            results = evaluate_case(
                model,
                case_id,
            )

        patient_results[case_id] = results

    # --------------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------------

    summary = {}

    for class_name in CLASS_NAMES.values():

        valid_dice = []
        false_positive_cases = 0

        total_ground_truth = 0
        total_predicted = 0

        for results in patient_results.values():

            metrics = results[class_name]

            dice = metrics["dice"]

            if dice is not None:
                valid_dice.append(dice)
            elif metrics["predicted_voxels"] > 0:
                false_positive_cases += 1

            total_ground_truth += (
                metrics["ground_truth_voxels"]
            )

            total_predicted += (
                metrics["predicted_voxels"]
            )

        summary[class_name] = {
            "mean_dice": (
                float(np.mean(valid_dice))
                if valid_dice else None
            ),
            "patients_with_class": len(valid_dice),
            "false_positive_cases": false_positive_cases,
            "total_ground_truth_voxels": total_ground_truth,
            "total_predicted_voxels": total_predicted,
        }

    available_class_dice = [
        metrics["mean_dice"]
        for metrics in summary.values()
        if metrics["mean_dice"] is not None
    ]

    mean_foreground_dice = (
        float(np.mean(available_class_dice))
        if available_class_dice else None
    )

    return {
        "patient_results": patient_results,
        "summary": summary,
        "mean_foreground_dice": mean_foreground_dice,
    }


# ============================================================
# Standalone checkpoint validation
# ============================================================

def main():

    from inference_3d import CHECKPOINT, create_model

    print("=" * 65)
    print("MedNeXt Full-Volume Validation")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Patch size: {PATCH_SIZE}")

    model = create_model(
        checkpoint_path=CHECKPOINT
    )

    results = evaluate_full_validation(model)

    print()
    print("=" * 65)
    print("FULL-VALIDATION RESULTS")
    print("=" * 65)

    for class_name, metrics in results["summary"].items():

        print()
        print(f"{class_name}:")

        dice = metrics["mean_dice"]

        if dice is None:
            print("  Mean Dice: N/A")
        else:
            print(f"  Mean Dice: {dice:.4f}")

        print(
            f"  Patients with class: "
            f"{metrics['patients_with_class']}"
        )

        print(
            f"  False-positive cases: "
            f"{metrics['false_positive_cases']}"
        )

        print(
            f"  Ground-truth voxels: "
            f"{metrics['total_ground_truth_voxels']:,}"
        )

        print(
            f"  Predicted voxels: "
            f"{metrics['total_predicted_voxels']:,}"
        )

    print()
    print(
        "Mean foreground Dice: "
        f"{results['mean_foreground_dice']:.4f}"
        if results["mean_foreground_dice"] is not None
        else "Mean foreground Dice: N/A"
    )

    print()
    print("Full-volume validation completed.")


if __name__ == "__main__":
    main()

