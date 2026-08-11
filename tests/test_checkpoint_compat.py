import os
import unittest

import torch

from csp_seg.model import CSPSeg


class CheckpointCompatibilityTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CSPSEG_LEGACY_CHECKPOINT"), "legacy checkpoint not configured")
    def test_legacy_state_dict_loads_strictly(self):
        checkpoint = torch.load(os.environ["CSPSEG_LEGACY_CHECKPOINT"], map_location="cpu")
        model = CSPSeg(4, 9, (512, 512), uni_weights=None)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.assertEqual(list(model.state_dict()), list(checkpoint["state_dict"]))


if __name__ == "__main__":
    unittest.main()
