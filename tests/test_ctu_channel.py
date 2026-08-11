import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from csp_seg.prepare_ctu_channel import convert_case


class CtuChannelTest(unittest.TestCase):
    @staticmethod
    def _write_reference(path: Path, shape=(3, 2)):
        reference = sitk.GetImageFromArray(np.zeros(shape, dtype=np.uint8))
        reference.SetSpacing((0.4, 0.7))
        reference.SetOrigin((2.0, 3.0))
        reference.SetDirection((0.0, -1.0, 1.0, 0.0))
        sitk.WriteImage(reference, str(path))
        return reference

    def test_metadata_and_transpose(self):
        with tempfile.TemporaryDirectory(prefix="cspseg-tests-") as tmp:
            root = Path(tmp)
            reference_path = root / "case_0000.nii.gz"
            ctu_path = root / "case.png"
            output_path = root / "case_0003.nii.gz"
            reference = self._write_reference(reference_path)
            Image.fromarray(np.arange(6, dtype=np.uint8).reshape(2, 3)).save(ctu_path)

            convert_case(ctu_path, reference_path, output_path, transpose=True)
            actual = sitk.ReadImage(str(output_path))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(actual), np.arange(6).reshape(2, 3).T)
            np.testing.assert_allclose(actual.GetSpacing(), reference.GetSpacing(), rtol=0, atol=1e-6)
            np.testing.assert_allclose(actual.GetOrigin(), reference.GetOrigin(), rtol=0, atol=1e-6)
            self.assertEqual(actual.GetDirection(), reference.GetDirection())

    def test_rejects_invalid_ctu_maps(self):
        invalid_maps = {
            "multi-channel": np.zeros((2, 3, 3), dtype=np.uint8),
            "negative": np.array([[0.0, -1.0, 1.0], [0.0, 1.0, 2.0]], dtype=np.float32),
            "non-finite": np.array([[0.0, np.nan, 1.0], [0.0, 1.0, 2.0]], dtype=np.float32),
            "non-integer": np.array([[0.0, 0.5, 1.0], [0.0, 1.0, 2.0]], dtype=np.float32),
            "wrong-size": np.zeros((4, 4), dtype=np.uint8),
        }
        with tempfile.TemporaryDirectory(prefix="cspseg-tests-") as tmp:
            root = Path(tmp)
            reference_path = root / "case_0000.nii.gz"
            output_path = root / "case_0003.nii.gz"
            self._write_reference(reference_path)
            for name, array in invalid_maps.items():
                with self.subTest(name=name):
                    suffix = ".png" if array.dtype == np.uint8 else ".tiff"
                    ctu_path = root / (name + suffix)
                    Image.fromarray(array).save(ctu_path)
                    with self.assertRaises(ValueError):
                        convert_case(ctu_path, reference_path, output_path, transpose=True)

    def test_accepts_integer_valued_float_depths_and_writes_integer_image(self):
        with tempfile.TemporaryDirectory(prefix="cspseg-tests-") as tmp:
            root = Path(tmp)
            reference_path = root / "case_0000.nii.gz"
            ctu_path = root / "case.tiff"
            output_path = root / "case_0003.nii.gz"
            self._write_reference(reference_path)
            Image.fromarray(np.arange(6, dtype=np.float32).reshape(2, 3)).save(ctu_path)

            convert_case(ctu_path, reference_path, output_path, transpose=True)
            actual = sitk.ReadImage(str(output_path))
            self.assertIn("integer", actual.GetPixelIDTypeAsString().lower())
            np.testing.assert_array_equal(
                sitk.GetArrayFromImage(actual), np.arange(6).reshape(2, 3).T
            )


if __name__ == "__main__":
    unittest.main()
