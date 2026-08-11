"""Evaluate NIfTI segmentations with Dice and sensitivity."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import nibabel as nib
import numpy as np


DEFAULT_CLASSES = (
    "Background",
    "Cortex",
    "Medulla",
    "Glomeruli",
    "Tubular Atrophy / Interstitial Fibrosis",
    "Interstitial Inflammatory Cell Aggregation",
    "Medium-Small Sized Arteries",
    "Arterioles",
    "Veins",
)


def case_metrics(prediction: np.ndarray, target: np.ndarray, num_classes: int) -> Dict[str, List[float]]:
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: prediction={prediction.shape}, target={target.shape}")
    pred = prediction.astype(np.int64, copy=False).ravel()
    gt = target.astype(np.int64, copy=False).ravel()
    if np.any(pred < 0) or np.any(pred >= num_classes) or np.any(gt < 0) or np.any(gt >= num_classes):
        raise ValueError(f"Labels must be in [0, {num_classes - 1}]")
    confusion = np.bincount(gt * num_classes + pred, minlength=num_classes ** 2).reshape(
        num_classes, num_classes
    )
    gt_count = confusion.sum(axis=1)
    pred_count = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    dice = np.full(num_classes, np.nan, dtype=np.float64)
    sensitivity = np.full(num_classes, np.nan, dtype=np.float64)
    dice_denominator = gt_count + pred_count
    np.divide(2.0 * true_positive, dice_denominator, out=dice, where=dice_denominator != 0)
    np.divide(true_positive, gt_count, out=sensitivity, where=gt_count != 0)
    return {"dice": dice.tolist(), "sensitivity": sensitivity.tolist()}


def _nan_json(value: float):
    return None if np.isnan(value) else float(value)


def _summary_statistics(values: np.ndarray):
    """Return mean, sample standard deviation, and count for finite values."""
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values)]
    count = int(valid.size)
    mean = float(valid.mean()) if count else np.nan
    std = float(valid.std(ddof=1)) if count >= 2 else np.nan
    return mean, std, count


def _per_class_statistics(values: np.ndarray):
    means = []
    stds = []
    counts = []
    for class_index in range(values.shape[1]):
        mean, std, count = _summary_statistics(values[:, class_index])
        means.append(mean)
        stds.append(std)
        counts.append(count)
    return means, stds, counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate CSP-Seg NIfTI predictions")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-classes", type=int, default=9)
    parser.add_argument("--exclude-background", action="store_true")
    parser.add_argument(
        "--percent",
        action="store_true",
        help="Write Dice and sensitivity on a 0-100 scale instead of 0-1",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.num_classes < 1:
        raise ValueError("--num-classes must be at least 1")
    predictions = sorted(pred_dir.glob("*.nii.gz"))
    if not predictions:
        raise FileNotFoundError(f"No .nii.gz predictions found in {pred_dir}")

    class_names = list(DEFAULT_CLASSES[: args.num_classes])
    if len(class_names) < args.num_classes:
        class_names.extend(f"Class {i}" for i in range(len(class_names), args.num_classes))
    included = list(range(1 if args.exclude_background else 0, args.num_classes))
    if not included:
        raise ValueError("No classes remain after excluding background")
    scale = 100.0 if args.percent else 1.0
    rows = []
    all_dice = []
    all_sensitivity = []
    case_mean_dice = []
    case_mean_sensitivity = []

    for pred_path in predictions:
        gt_path = gt_dir / pred_path.name
        if not gt_path.is_file():
            raise FileNotFoundError(f"Ground truth not found: {gt_path}")
        pred = np.asanyarray(nib.load(str(pred_path)).dataobj)
        gt = np.asanyarray(nib.load(str(gt_path)).dataobj)
        metrics = case_metrics(pred, gt, args.num_classes)
        dice = np.asarray(metrics["dice"], dtype=np.float64) * scale
        sensitivity = np.asarray(metrics["sensitivity"], dtype=np.float64) * scale
        all_dice.append(dice)
        all_sensitivity.append(sensitivity)
        row = {"case": pred_path.name}
        for index, name in enumerate(class_names):
            row[f"dice_{index}_{name}"] = dice[index]
            row[f"sensitivity_{index}_{name}"] = sensitivity[index]
        row["mean_dice"] = _summary_statistics(dice[included])[0]
        row["mean_sensitivity"] = _summary_statistics(sensitivity[included])[0]
        case_mean_dice.append(row["mean_dice"])
        case_mean_sensitivity.append(row["mean_sensitivity"])
        rows.append(row)

    csv_path = output_dir / "per_case_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    dice_array = np.stack(all_dice)
    sensitivity_array = np.stack(all_sensitivity)
    dice_means, dice_stds, dice_counts = _per_class_statistics(dice_array)
    sensitivity_means, sensitivity_stds, sensitivity_counts = _per_class_statistics(
        sensitivity_array
    )
    mean_dice, dice_std, valid_cases_dice = _summary_statistics(case_mean_dice)
    mean_sensitivity, sensitivity_std, valid_cases_sensitivity = _summary_statistics(
        case_mean_sensitivity
    )
    summary = {
        "num_cases": len(rows),
        "include_background": not args.exclude_background,
        "metric_scale": "percent" if args.percent else "fraction",
        "classes": class_names,
        "mean_dice_per_class": [_nan_json(v) for v in dice_means],
        "dice_std_per_class": [_nan_json(v) for v in dice_stds],
        "valid_cases_dice_per_class": dice_counts,
        "mean_sensitivity_per_class": [_nan_json(v) for v in sensitivity_means],
        "sensitivity_std_per_class": [_nan_json(v) for v in sensitivity_stds],
        "valid_cases_sensitivity_per_class": sensitivity_counts,
        "mean_dice": _nan_json(mean_dice),
        "dice_std": _nan_json(dice_std),
        "valid_cases_dice": valid_cases_dice,
        "mean_sensitivity": _nan_json(mean_sensitivity),
        "sensitivity_std": _nan_json(sensitivity_std),
        "valid_cases_sensitivity": valid_cases_sensitivity,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
