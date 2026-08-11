"""Command-line training and validation for CSP-Seg."""

import argparse
import os
from pathlib import Path
from typing import Optional, Sequence

from batchgenerators.utilities.file_and_folder_operations import join

from nnunet.paths import default_plans_identifier, network_training_output_dir, preprocessing_output_dir
from nnunet.training.network_training.CSPTrainer import CSPTrainer
from nnunet.utilities.task_name_id_conversion import convert_id_to_task_name


def _task_name(task: str) -> str:
    return task if task.startswith("Task") else convert_id_to_task_name(int(task))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or validate CSP-Seg with nnU-Net v1")
    parser.add_argument("--task", required=True, help="nnU-Net task ID or TaskXXX name")
    parser.add_argument("--fold", default="1", help="Cross-validation fold or 'all'")
    parser.add_argument("--uni-weights", help="Path to the UNI ViT-L/16 state dict")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--initial-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-5)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--disable-nesterov", action="store_true")
    parser.add_argument("--patch-size", type=int, nargs=2, default=(512, 512), metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--plans", default="nnUNet_UNI", help="Plans identifier")
    parser.add_argument("--fp32", action="store_true", help="Disable automatic mixed precision")
    parser.add_argument("--non-deterministic", action="store_true")
    parser.add_argument("--compressed-data", action="store_true", help="Do not unpack preprocessed NPZ files")
    parser.add_argument("--continue-training", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--checkpoint", choices=("best", "final", "latest"), default="best")
    parser.add_argument("--save-npz", action="store_true")
    parser.add_argument("--disable-postprocessing", action="store_true")
    parser.add_argument("--num-threads", type=int)
    parser.add_argument("--output-folder", help="Override the default nnU-Net results folder")
    return parser


def _load_checkpoint(trainer: CSPTrainer, checkpoint: str, train: bool = False) -> None:
    if checkpoint == "best":
        trainer.load_best_checkpoint(train=train)
    elif checkpoint == "final":
        trainer.load_final_checkpoint(train=train)
    else:
        trainer.load_latest_checkpoint(train=train)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if preprocessing_output_dir is None or network_training_output_dir is None:
        raise RuntimeError("nnUNet_preprocessed and RESULTS_FOLDER must be configured")
    if not args.validation_only and not args.uni_weights:
        raise ValueError("--uni-weights is required for training")
    if args.num_threads is not None:
        os.environ["nnUNet_def_n_proc"] = str(args.num_threads)

    task = _task_name(args.task)
    fold = args.fold if args.fold == "all" else int(args.fold)
    plans_file = join(preprocessing_output_dir, task, args.plans + "_plans_2D.pkl")
    if not Path(plans_file).is_file():
        raise FileNotFoundError(f"Plans file not found: {plans_file}")
    dataset_directory = join(preprocessing_output_dir, task)
    output_base = args.output_folder or join(
        network_training_output_dir,
        "2d",
        "CSP-Seg",
        task,
        "CSPTrainer__" + args.plans,
    )

    trainer = CSPTrainer(
        plans_file=plans_file,
        fold=fold,
        output_folder=output_base,
        dataset_directory=dataset_directory,
        batch_dice=True,
        stage=0,
        unpack_data=not args.compressed_data,
        deterministic=not args.non_deterministic,
        fp16=not args.fp32,
        epochs=args.epochs,
        initial_lr=args.initial_lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        nesterov=not args.disable_nesterov,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        uni_weights=args.uni_weights,
        seed=args.seed,
    )
    trainer.initialize(training=not args.validation_only)

    if args.validation_only:
        _load_checkpoint(trainer, args.checkpoint, train=False)
    else:
        if args.continue_training:
            trainer.load_latest_checkpoint(train=True)
        trainer.run_training()
        trainer.load_best_checkpoint(train=False)

    trainer.network.eval()
    trainer.validate(
        do_mirroring=False,
        save_softmax=args.save_npz,
        validation_folder_name="validation_raw",
        run_postprocessing_on_folds=not args.disable_postprocessing,
        overwrite=True,
    )


if __name__ == "__main__":
    main()
