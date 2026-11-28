from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import (
    create_mednext_v1,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT.parent
    / "2-step-segmentation-kidney-tumor-and-cyst"
    / "data"
    / "KiTS23"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "mednext_s"
    / "best_model.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions_3d"

CASE_ID = "case_00083"

PATCH_SIZE = (32, 128, 128)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Utility functions
# ============================================================

def dice_score(prediction, target, class_index, smooth=1e-5):
    pred = prediction == class_index
    true = target == class_index

    intersection = np.logical_and(pred, true).sum()
    pred_sum = pred.sum()
    true_sum = true.sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        pred_sum + true_sum + smooth
    )

    return float(dice)


def get_starts(size, patch_size):
    """
    Generate patch start positions that guarantee
    complete coverage of one dimension.
    """

    if size <= patch_size:
        return [0]

    starts = list(
        range(
            0,
            size - patch_size + 1,
            patch_size,
        )
    )

    final_start = size - patch_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def load_case(case_id, data_root=None):
    if data_root is None:
        data_root = DATA_ROOT

    case_dir = Path(data_root) / case_id

    image_path = case_dir / "imaging.nii.gz"
    label_path = case_dir / "segmentation.nii.gz"

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not label_path.exists():
        raise FileNotFoundError(
            f"Segmentation not found: {label_path}"
        )

    image_nii = nib.load(str(image_path))
    label_nii = nib.load(str(label_path))

    if image_nii.shape != label_nii.shape:
        raise ValueError(
            f"{case_id}: image-label shape mismatch: "
            f"{image_nii.shape} vs {label_nii.shape}"
        )

    if not np.allclose(
        image_nii.affine,
        label_nii.affine,
        atol=1e-5,
        rtol=0,
    ):
        raise ValueError(
            f"{case_id}: image-label affine mismatch."
        )

    image = image_nii.get_fdata(
        dtype=np.float32
    )

    label = np.asarray(
        label_nii.dataobj,
        dtype=np.int16,
    )

    return image, label, image_nii


def normalize_ct(image):
    """
    EXACTLY matches KiTS23Dataset preprocessing.

    Clip:
        [-1000, 1000]

    Scale:
        (image + 1000) / 2000
    """

    image = np.clip(
        image,
        -1000,
        1000,
    )

    image = (
        image + 1000
    ) / 2000.0

    return image.astype(
        np.float32
    )


# ============================================================
# Model
# ============================================================

def create_model(checkpoint_path=None):
    model = create_mednext_v1(
        num_input_channels=1,
        num_classes=4,
        model_id="S",
        kernel_size=3,
        deep_supervision=False,
    )

    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(
            checkpoint
        )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# Whole-volume inference
# ============================================================

@torch.no_grad()
def predict_volume(
    model,
    image,
    patch_size=None,
    device=None,
):
    """
    Run patch-based inference over the complete
    3D volume.

    Overlapping regions are averaged through
    probability accumulation.
    """

    if patch_size is None:
        patch_size = PATCH_SIZE

    if device is None:
        device = DEVICE

    patch_size = tuple(patch_size)

    if len(patch_size) != 3 or any(
        size <= 0 for size in patch_size
    ):
        raise ValueError(
            f"Invalid 3D patch size: {patch_size}"
        )

    original_shape = image.shape

    print(
        f"Original volume shape: {original_shape}"
    )

    pd, ph, pw = patch_size

    # --------------------------------------------------------
    # Pad volume so every dimension can contain a full patch
    # --------------------------------------------------------

    padded_shape = tuple(
        max(original_shape[i], patch_size[i])
        for i in range(3)
    )

    pad_width = []

    for i in range(3):
        pad_width.append(
            (
                0,
                padded_shape[i] - original_shape[i],
            )
        )

    image_padded = np.pad(
        image,
        pad_width,
        mode="constant",
        constant_values=0,
    )

    print(
        f"Padded volume shape: {image_padded.shape}"
    )

    # --------------------------------------------------------
    # Patch positions
    # --------------------------------------------------------

    d_starts = get_starts(
        padded_shape[0],
        pd,
    )

    h_starts = get_starts(
        padded_shape[1],
        ph,
    )

    w_starts = get_starts(
        padded_shape[2],
        pw,
    )

    total_patches = (
        len(d_starts)
        * len(h_starts)
        * len(w_starts)
    )

    print(
        f"Patch grid: "
        f"{len(d_starts)} × "
        f"{len(h_starts)} × "
        f"{len(w_starts)}"
    )

    print(
        f"Total patches: {total_patches}"
    )

    # --------------------------------------------------------
    # CPU probability accumulator
    #
    # 4 classes:
    #   0 background
    #   1 kidney
    #   2 tumor
    #   3 cyst
    # --------------------------------------------------------

    probability_sum = np.zeros(
        (
            4,
            *padded_shape,
        ),
        dtype=np.float32,
    )

    probability_count = np.zeros(
        padded_shape,
        dtype=np.float32,
    )

    # --------------------------------------------------------
    # Process patches
    # --------------------------------------------------------

    patch_number = 0

    for d in d_starts:
        for h in h_starts:
            for w in w_starts:

                patch_number += 1

                patch = image_padded[
                    d:d + pd,
                    h:h + ph,
                    w:w + pw,
                ]

                patch_tensor = torch.from_numpy(
                    patch
                ).unsqueeze(0).unsqueeze(0)

                patch_tensor = patch_tensor.to(
                    device,
                    non_blocking=True,
                )

                logits = model(
                    patch_tensor
                )

                probabilities = torch.softmax(
                    logits,
                    dim=1,
                )

                probabilities = (
                    probabilities
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )

                probability_sum[
                    :,
                    d:d + pd,
                    h:h + ph,
                    w:w + pw,
                ] += probabilities

                probability_count[
                    d:d + pd,
                    h:h + ph,
                    w:w + pw,
                ] += 1.0

                if (
                    patch_number == 1
                    or patch_number % 10 == 0
                    or patch_number == total_patches
                ):
                    print(
                        f"Processed "
                        f"{patch_number}/"
                        f"{total_patches}"
                    )

    # --------------------------------------------------------
    # Average overlapping predictions
    # --------------------------------------------------------

    probability_sum /= (
        probability_count[
            np.newaxis,
            ...
        ] + 1e-8
    )

    prediction = np.argmax(
        probability_sum,
        axis=0,
    ).astype(np.uint8)

    # --------------------------------------------------------
    # Remove padding
    # --------------------------------------------------------

    prediction = prediction[
        :original_shape[0],
        :original_shape[1],
        :original_shape[2],
    ]

    return prediction


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("MedNeXt Whole-Volume 3D Inference")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Case:   {CASE_ID}")
    print(f"Checkpoint: {CHECKPOINT}")
    print()

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("Loading MedNeXt-S...")

    model = create_model()

    print("Model loaded.")
    print()

    # --------------------------------------------------------
    # Load case
    # --------------------------------------------------------

    print(
        f"Loading {CASE_ID}..."
    )

    image, target, image_nii = load_case(
        CASE_ID
    )

    print(
        f"Image shape: {image.shape}"
    )

    print(
        f"Target shape: {target.shape}"
    )

    print(
        "Ground-truth labels:",
        np.unique(target),
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    image = normalize_ct(image)

    print(
        f"Normalized image range: "
        f"{image.min():.4f} - "
        f"{image.max():.4f}"
    )

    print()

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    print("Starting whole-volume inference...")

    prediction = predict_volume(
        model,
        image,
    )

    print()
    print("Inference complete.")

    # --------------------------------------------------------
    # Prediction statistics
    # --------------------------------------------------------

    print()
    print("Prediction labels:")

    for class_index in range(4):

        count = np.sum(
            prediction == class_index
        )

        print(
            f"  Class {class_index}: "
            f"{count:,} voxels"
        )

    # --------------------------------------------------------
    # Dice evaluation
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("WHOLE-VOLUME DICE")
    print("=" * 60)

    class_names = {
        1: "Kidney",
        2: "Tumor",
        3: "Cyst",
    }

    dice_values = []

    for class_index, name in class_names.items():

        dice = dice_score(
            prediction,
            target,
            class_index,
        )

        dice_values.append(dice)

        print(
            f"{name:8s}: {dice:.4f}"
        )

    mean_dice = np.mean(
        dice_values
    )

    print(
        f"{'Mean':8s}: {mean_dice:.4f}"
    )

    # --------------------------------------------------------
    # Save NIfTI
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"{CASE_ID}_prediction.nii.gz"
    )

    prediction_nii = nib.Nifti1Image(
        prediction,
        image_nii.affine,
        image_nii.header,
    )

    nib.save(
        prediction_nii,
        str(output_path),
    )

    print()
    print("=" * 60)
    print("3D SEGMENTATION SAVED")
    print("=" * 60)

    print(output_path)

    print()
    print("Done.")


if __name__ == "__main__":
    main()