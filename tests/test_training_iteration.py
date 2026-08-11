import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import load_pickle

from csp_seg.model import CSPSeg
from nnunet.training.network_training.CSPTrainer import CSPTrainer


class TrainingIterationTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CSPSEG_RUN_TRAIN_TEST") == "1", "large model training smoke test")
    def test_single_cpu_iteration(self):
        with tempfile.TemporaryDirectory(prefix="cspseg-tests-") as output:
            trainer = CSPTrainer(
                plans_file="unused.pkl",
                fold=0,
                output_folder=output,
                dataset_directory=None,
                patch_size=(64, 64),
                batch_size=1,
                fp16=False,
                uni_weights=None,
            )
            trainer.network = CSPSeg(4, 9, (64, 64), uni_weights=None)
            trainer.patch_size = np.asarray((64, 64))
            trainer.batch_size = 1
            trainer.num_classes = 9
            trainer.plans = {
                "num_classes": 8,
                "plans_per_stage": {0: {"patch_size": trainer.patch_size, "batch_size": 1}},
            }
            trainer.initialize_optimizer_and_scheduler()
            trainer.was_initialized = True
            batch = {
                "data": np.random.RandomState(0).normal(size=(1, 4, 64, 64)).astype(np.float32),
                "target": np.random.RandomState(1).randint(0, 9, size=(1, 1, 64, 64)).astype(np.float32),
            }
            loss = trainer.run_iteration(iter([batch]), do_backprop=True, run_online_evaluation=False)
            self.assertTrue(np.isfinite(loss).all())

            # Use a small network to exercise nnU-Net's checkpoint plumbing;
            # strict compatibility of the full model is covered separately.
            trainer.network = torch.nn.Conv2d(4, 9, kernel_size=1)
            trainer.initialize_optimizer_and_scheduler()
            trainer.all_tr_losses = [float(loss)]
            checkpoint = str(Path(output) / "smoke.model")
            trainer.save_checkpoint(checkpoint)
            reference = next(trainer.network.parameters()).detach().clone()
            with torch.no_grad():
                next(trainer.network.parameters()).add_(1)
            trainer.load_checkpoint(checkpoint, train=True)
            self.assertTrue(torch.equal(reference, next(trainer.network.parameters())))

            metadata = load_pickle(checkpoint + ".pkl")
            self.assertEqual(metadata["model_name"], "CSPSeg")
            self.assertEqual(metadata["num_classes"], 9)
            self.assertEqual(metadata["patch_size"], [64, 64])
            self.assertEqual(metadata["batch_size"], 1)


if __name__ == "__main__":
    unittest.main()
