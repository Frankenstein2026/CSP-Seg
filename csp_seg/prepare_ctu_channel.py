"""Convert CTU maps into nnU-Net modality 0003 NIfTI files."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import SimpleITK as sitk
from PIL import Image


def _case_ids(images_dir: Path):
    suffix = "_0000.nii.gz"
    return sorted(path.name[: -len(suffix)] for path in images_dir.glob(f"*{suffix}"))


def _validate_ctu_array(ctu: np.ndarray, ctu_path: Path) -> np.ndarray:
    if ctu.ndim != 2:
        raise ValueError(f"CTU map must be single-channel: {ctu_path} has shape {ctu.shape}")
    if not np.issubdtype(ctu.dtype, np.number):
        raise ValueError(f"CTU map must contain numeric depth values: {ctu_path}")
    if not np.all(np.isfinite(ctu)):
        raise ValueError(f"CTU map must contain only finite depth values: {ctu_path}")
    if np.any(ctu < 0):
        raise ValueError(f"CTU map must contain non-negative depth values: {ctu_path}")
    if not np.all(ctu == np.rint(ctu)):
        raise ValueError(f"CTU map must contain discrete integer depth values: {ctu_path}")
    if not np.issubdtype(ctu.dtype, np.integer):
        ctu = ctu.astype(np.uint32)
    return ctu


def convert_case(
    ctu_path: Path,
    reference_path: Path,
    output_path: Path,
    transpose: bool = True,
) -> None:
    reference = sitk.ReadImage(str(reference_path))
    ctu = np.asarray(Image.open(ctu_path))
    ctu = _validate_ctu_array(ctu, ctu_path)
    if transpose:
        ctu = ctu.T
    if reference.GetDimension() == 3:
        if reference.GetSize()[2] != 1:
            raise ValueError(f"Only 2D or singleton-depth references are supported: {reference_path}")
        ctu = ctu[None]
    ctu_image = sitk.GetImageFromArray(np.ascontiguousarray(ctu))
    if ctu_image.GetSize() != reference.GetSize():
        raise ValueError(
            f"Size mismatch for {ctu_path.name}: CTU={ctu_image.GetSize()}, "
            f"reference={reference.GetSize()}"
        )
    ctu_image.CopyInformation(reference)
    sitk.WriteImage(ctu_image, str(output_path), useCompression=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create nnU-Net CTU modality files")
    parser.add_argument("--ctu-dir", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--pattern", default="{case_id}.png", help="CTU filename format")
    parser.add_argument("--no-transpose", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    ctu_dir = Path(args.ctu_dir)
    images_dir = Path(args.images_dir)
    if not ctu_dir.is_dir() or not images_dir.is_dir():
        raise NotADirectoryError("--ctu-dir and --images-dir must be existing directories")
    case_ids = _case_ids(images_dir)
    if not case_ids:
        raise FileNotFoundError(f"No *_0000.nii.gz files found in {images_dir}")
    for case_id in case_ids:
        ctu_path = ctu_dir / args.pattern.format(case_id=case_id)
        reference_path = images_dir / f"{case_id}_0000.nii.gz"
        output_path = images_dir / f"{case_id}_0003.nii.gz"
        if not ctu_path.is_file():
            raise FileNotFoundError(f"CTU map not found: {ctu_path}")
        if output_path.exists() and not args.overwrite:
            continue
        convert_case(ctu_path, reference_path, output_path, transpose=not args.no_transpose)


if __name__ == "__main__":
    main()
