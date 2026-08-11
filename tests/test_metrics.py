import csv
import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from csp_seg.evaluate import DEFAULT_CLASSES, case_metrics, main


class MetricsTest(unittest.TestCase):
    def test_public_class_schema_matches_dataset_config_and_readme(self):
        expected = [
            "Background",
            "Cortex",
            "Medulla",
            "Glomeruli",
            "Tubular Atrophy / Interstitial Fibrosis",
            "Interstitial Inflammatory Cell Aggregation",
            "Medium-Small Sized Arteries",
            "Arterioles",
            "Veins",
        ]
        repository = Path(__file__).resolve().parents[1]
        with (repository / "configs" / "dataset.json.example").open(encoding="utf-8") as handle:
            dataset = json.load(handle)
        self.assertEqual(list(DEFAULT_CLASSES), expected)
        self.assertEqual([dataset["labels"][str(i)] for i in range(9)], expected)
        readme = (repository / "README.md").read_text(encoding="utf-8")
        for class_name in expected:
            self.assertIn(class_name, readme)

    def test_known_confusion_matrix(self):
        target = np.array([[0, 0], [1, 1]])
        prediction = np.array([[0, 1], [1, 1]])
        result = case_metrics(prediction, target, num_classes=2)
        self.assertAlmostEqual(result["dice"][0], 2.0 / 3.0)
        self.assertAlmostEqual(result["dice"][1], 0.8)
        self.assertAlmostEqual(result["sensitivity"][0], 0.5)
        self.assertAlmostEqual(result["sensitivity"][1], 1.0)

    def test_empty_class_is_nan(self):
        target = np.zeros((2, 2), dtype=np.uint8)
        result = case_metrics(target, target, num_classes=2)
        self.assertTrue(np.isnan(result["dice"][1]))
        self.assertTrue(np.isnan(result["sensitivity"][1]))

    def test_nifti_csv_json_outputs_and_background_option(self):
        with tempfile.TemporaryDirectory(prefix="cspseg-tests-") as tmp:
            root = Path(tmp)
            pred_dir = root / "pred"
            gt_dir = root / "gt"
            pred_dir.mkdir()
            gt_dir.mkdir()
            target = np.array([[0, 1], [2, 2]], dtype=np.uint8)
            prediction = np.array([[0, 2], [2, 2]], dtype=np.uint8)
            affine = np.eye(4)
            nib.save(nib.Nifti1Image(prediction, affine), pred_dir / "case.nii.gz")
            nib.save(nib.Nifti1Image(target, affine), gt_dir / "case.nii.gz")

            output_all = root / "all"
            main([
                "--pred-dir", str(pred_dir),
                "--gt-dir", str(gt_dir),
                "--output-dir", str(output_all),
                "--num-classes", "3",
            ])
            with (output_all / "per_case_metrics.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            with (output_all / "summary.json").open(encoding="utf-8") as handle:
                summary_all = json.load(handle)
            self.assertEqual(len(rows), 1)
            self.assertTrue(summary_all["include_background"])
            self.assertEqual(summary_all["metric_scale"], "fraction")
            self.assertIsNone(summary_all["dice_std"])
            self.assertIsNone(summary_all["sensitivity_std"])
            self.assertEqual(summary_all["valid_cases_dice"], 1)
            self.assertEqual(summary_all["valid_cases_sensitivity"], 1)

            output_fg = root / "foreground"
            main([
                "--pred-dir", str(pred_dir),
                "--gt-dir", str(gt_dir),
                "--output-dir", str(output_fg),
                "--num-classes", "3",
                "--exclude-background",
            ])
            with (output_fg / "summary.json").open(encoding="utf-8") as handle:
                summary_fg = json.load(handle)
            self.assertFalse(summary_fg["include_background"])
            self.assertNotEqual(summary_all["mean_dice"], summary_fg["mean_dice"])

    def test_percent_sample_std_and_case_first_aggregation(self):
        with tempfile.TemporaryDirectory(prefix="cspseg-tests-") as tmp:
            root = Path(tmp)
            pred_dir = root / "pred"
            gt_dir = root / "gt"
            pred_dir.mkdir()
            gt_dir.mkdir()
            affine = np.eye(4)
            target = np.array([[0, 0], [1, 1]], dtype=np.uint8)
            predictions = {
                "case_a.nii.gz": np.array([[0, 1], [1, 1]], dtype=np.uint8),
                "case_b.nii.gz": target,
            }
            for filename, prediction in predictions.items():
                nib.save(nib.Nifti1Image(prediction, affine), pred_dir / filename)
                nib.save(nib.Nifti1Image(target, affine), gt_dir / filename)

            output_dir = root / "metrics"
            main([
                "--pred-dir", str(pred_dir),
                "--gt-dir", str(gt_dir),
                "--output-dir", str(output_dir),
                "--num-classes", "2",
                "--percent",
            ])

            with (output_dir / "per_case_metrics.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            with (output_dir / "summary.json").open(encoding="utf-8") as handle:
                summary = json.load(handle)

            case_means = np.array([(2.0 / 3.0 + 0.8) / 2.0, 1.0]) * 100.0
            sensitivity_case_means = np.array([(0.5 + 1.0) / 2.0, 1.0]) * 100.0
            self.assertEqual(summary["metric_scale"], "percent")
            self.assertAlmostEqual(float(rows[0]["dice_0_Background"]), 200.0 / 3.0)
            self.assertAlmostEqual(summary["mean_dice"], case_means.mean())
            self.assertAlmostEqual(summary["dice_std"], case_means.std(ddof=1))
            self.assertAlmostEqual(summary["mean_sensitivity"], sensitivity_case_means.mean())
            self.assertAlmostEqual(
                summary["sensitivity_std"], sensitivity_case_means.std(ddof=1)
            )
            self.assertAlmostEqual(summary["dice_std_per_class"][0],
                                   np.array([200.0 / 3.0, 100.0]).std(ddof=1))
            self.assertEqual(summary["valid_cases_dice_per_class"], [2, 2])
            self.assertEqual(summary["valid_cases_sensitivity_per_class"], [2, 2])


if __name__ == "__main__":
    unittest.main()
