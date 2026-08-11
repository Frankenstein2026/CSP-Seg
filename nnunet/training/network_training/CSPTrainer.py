# SPDX-License-Identifier: Apache-2.0
# Modified by the CSP-Seg authors in 2026.
"""nnU-Net v1 trainer for CSP-Seg."""

from copy import deepcopy
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from batchgenerators.utilities.file_and_folder_operations import join, load_pickle, maybe_mkdir_p, save_pickle

from csp_seg.model import CSPSeg
from nnunet.training.data_augmentation.data_augmentation_moreDA import get_moreDA_augmentation
from nnunet.training.dataloading.dataset_loading import unpack_dataset
from nnunet.training.network_training.network_trainer import NetworkTrainer
from nnunet.training.network_training.nnUNetTrainer import nnUNetTrainer
from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2
from nnunet.utilities.nd_softmax import softmax_helper


class CSPTrainer(nnUNetTrainerV2):
    """Train CSP-Seg with nnU-Net v1 preprocessing and inference."""

    def __init__(
        self,
        plans_file: str,
        fold,
        output_folder: Optional[str] = None,
        dataset_directory: Optional[str] = None,
        batch_dice: bool = True,
        stage: Optional[int] = None,
        unpack_data: bool = True,
        deterministic: bool = True,
        fp16: bool = False,
        epochs: int = 400,
        initial_lr: float = 5e-4,
        weight_decay: float = 3e-5,
        momentum: float = 0.99,
        nesterov: bool = True,
        patch_size: Sequence[int] = (512, 512),
        batch_size: int = 4,
        uni_weights: Optional[str] = None,
        seed: int = 12345,
    ):
        super().__init__(
            plans_file,
            fold,
            output_folder,
            dataset_directory,
            batch_dice,
            stage,
            unpack_data,
            deterministic,
            fp16,
        )
        self.max_num_epochs = int(epochs)
        self.initial_lr = float(initial_lr)
        self.weight_decay = float(weight_decay)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.patch_size_override = tuple(int(i) for i in patch_size)
        self.batch_size_override = int(batch_size)
        self.uni_weights = str(Path(uni_weights).expanduser()) if uni_weights else None
        self.seed = int(seed)
        self.pin_memory = True
        self.save_every = 10
        self.save_latest_only = True
        self._initializing_for_training = False

        # Store a portable constructor payload. A full CSP-Seg checkpoint contains
        # the UNI encoder, so restoring it does not require the original UNI file.
        self.init_args = (
            plans_file,
            fold,
            output_folder,
            dataset_directory,
            batch_dice,
            stage,
            unpack_data,
            deterministic,
            fp16,
            self.max_num_epochs,
            self.initial_lr,
            self.weight_decay,
            self.momentum,
            self.nesterov,
            self.patch_size_override,
            self.batch_size_override,
            None,
            self.seed,
        )
        self._set_seed()

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        if self.deterministic:
            cudnn.deterministic = True
            cudnn.benchmark = False

    def initialize(self, training: bool = True, force_load_plans: bool = False):
        if self.was_initialized:
            self.print_to_log_file("Already initialized; skipping initialization")
            return

        maybe_mkdir_p(self.output_folder)
        if force_load_plans or self.plans is None:
            self.load_plans_file()
        self.process_plans(self.plans)

        if len(self.patch_size_override) != len(self.patch_size):
            raise ValueError(
                f"Patch-size rank mismatch: plans={tuple(self.patch_size)}, "
                f"override={self.patch_size_override}"
            )
        self.patch_size = np.asarray(self.patch_size_override, dtype=int)
        self.batch_size = self.batch_size_override
        stage_plans = self.plans["plans_per_stage"][self.stage]
        stage_plans["patch_size"] = self.patch_size.copy()
        stage_plans["batch_size"] = self.batch_size

        self.setup_DA_params()
        self.folder_with_preprocessed_data = join(
            self.dataset_directory,
            self.plans["data_identifier"] + "_stage%d" % self.stage,
        ) if self.dataset_directory is not None else None

        if training:
            self.dl_tr, self.dl_val = self.get_basic_generators()
            if self.unpack_data:
                self.print_to_log_file("Unpacking dataset")
                unpack_dataset(self.folder_with_preprocessed_data)
                self.print_to_log_file("Dataset unpacked")
            self.tr_gen, self.val_gen = get_moreDA_augmentation(
                self.dl_tr,
                self.dl_val,
                self.data_aug_params["patch_size_for_spatialtransform"],
                self.data_aug_params,
                deep_supervision_scales=None,
                pin_memory=self.pin_memory,
                use_nondetMultiThreadedAugmenter=False,
            )
            self.print_to_log_file(
                "TRAINING KEYS:\n%s" % str(self.dataset_tr.keys()),
                also_print_to_console=False,
            )
            self.print_to_log_file(
                "VALIDATION KEYS:\n%s" % str(self.dataset_val.keys()),
                also_print_to_console=False,
            )

        self._initializing_for_training = bool(training)
        self.initialize_network()
        self.initialize_optimizer_and_scheduler()
        self.was_initialized = True

    def setup_DA_params(self):
        super().setup_DA_params()
        self.data_aug_params = deepcopy(self.data_aug_params)
        self.data_aug_params["ctu_move"] = True

    def initialize_network(self):
        if self._initializing_for_training and self.uni_weights is None:
            raise ValueError("--uni-weights is required when starting CSP-Seg training")
        self.network = CSPSeg(
            in_ch=self.num_input_channels,
            out_ch=self.num_classes,
            img_size=tuple(int(i) for i in self.patch_size),
            uni_weights=self.uni_weights,
        )
        self.network.do_ds = False
        self.network.inference_apply_nonlin = softmax_helper
        if torch.cuda.is_available():
            self.network.cuda()

    def initialize_optimizer_and_scheduler(self):
        self.optimizer = torch.optim.SGD(
            self.network.parameters(),
            self.initial_lr,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
            nesterov=self.nesterov,
        )
        self.lr_scheduler = None

    def save_checkpoint(self, fname, save_optimizer=True):
        """Save nnU-Net metadata together with CSP-Seg reproduction details."""
        super().save_checkpoint(fname, save_optimizer)
        metadata = load_pickle(fname + ".pkl")
        metadata.update(
            model_name="CSPSeg",
            num_classes=int(self.num_classes),
            patch_size=[int(value) for value in self.patch_size],
            batch_size=int(self.batch_size),
            plans=self.plans,
        )
        save_pickle(metadata, fname + ".pkl")

    def run_online_evaluation(self, output, target):
        return nnUNetTrainer.run_online_evaluation(self, output, target)

    def on_epoch_end(self):
        # Preserve nnU-Net logging/checkpoint bookkeeping while training for the
        # explicitly requested number of epochs.
        NetworkTrainer.on_epoch_end(self)
        return self.epoch < self.max_num_epochs


class myTrainer(CSPTrainer):
    """Compatibility shim for checkpoints produced by the research code."""

    def __init__(
        self,
        plans_file,
        fold,
        output_folder=None,
        dataset_directory=None,
        batch_dice=True,
        stage=None,
        unpack_data=True,
        deterministic=True,
        fp16=False,
        seed=12345,
    ):
        super().__init__(
            plans_file=plans_file,
            fold=fold,
            output_folder=output_folder,
            dataset_directory=dataset_directory,
            batch_dice=batch_dice,
            stage=stage,
            unpack_data=unpack_data,
            deterministic=deterministic,
            fp16=fp16,
            epochs=400,
            initial_lr=5e-4,
            patch_size=(512, 512),
            batch_size=4,
            uni_weights=None,
            seed=seed,
        )
        # Legacy metadata stores exactly these ten positional arguments.
        self.init_args = (
            plans_file,
            fold,
            output_folder,
            dataset_directory,
            batch_dice,
            stage,
            unpack_data,
            deterministic,
            fp16,
            seed,
        )
