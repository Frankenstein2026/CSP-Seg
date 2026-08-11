"""Folder-based nnU-Net inference for CSP-Seg."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from nnunet.inference.predict import predict_from_folder


CHECKPOINT_NAMES = {
    "best": "model_best",
    "final": "model_final_checkpoint",
    "latest": "model_latest",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CSP-Seg inference on four-channel NIfTI cases")
    parser.add_argument("--model-folder", required=True)
    parser.add_argument("--input-folder", required=True)
    parser.add_argument("--output-folder", required=True)
    parser.add_argument("--fold", type=int, action="append", default=None, help="Repeat to ensemble folds")
    parser.add_argument("--checkpoint", choices=tuple(CHECKPOINT_NAMES), default="best")
    parser.add_argument("--save-npz", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Enable mirrored test-time augmentation")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--disable-postprocessing", action="store_true")
    parser.add_argument("--step-size", type=float, default=0.5)
    parser.add_argument("--preprocess-workers", type=int, default=2)
    parser.add_argument("--save-workers", type=int, default=2)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    model_folder = Path(args.model_folder).expanduser().resolve()
    input_folder = Path(args.input_folder).expanduser().resolve()
    if not (model_folder / "plans.pkl").is_file():
        raise FileNotFoundError(f"Missing plans.pkl in model folder: {model_folder}")
    if not input_folder.is_dir():
        raise NotADirectoryError(f"Input folder not found: {input_folder}")

    folds = args.fold if args.fold is not None else [1]
    predict_from_folder(
        model=str(model_folder),
        input_folder=str(input_folder),
        output_folder=str(Path(args.output_folder).expanduser().resolve()),
        folds=folds,
        save_npz=args.save_npz,
        num_threads_preprocessing=args.preprocess_workers,
        num_threads_nifti_save=args.save_workers,
        lowres_segmentations=None,
        part_id=0,
        num_parts=1,
        tta=args.tta,
        mixed_precision=not args.fp32,
        overwrite_existing=args.overwrite,
        mode="normal",
        step_size=args.step_size,
        checkpoint_name=CHECKPOINT_NAMES[args.checkpoint],
        disable_postprocessing=args.disable_postprocessing,
    )


if __name__ == "__main__":
    main()
