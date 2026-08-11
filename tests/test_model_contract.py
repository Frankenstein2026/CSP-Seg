import os
import unittest

import torch

from csp_seg.model import (
    CSPSeg,
    CTUFeaturePyramid,
    CTUPriorGuidedAttention,
    MultiScaleDecoder,
)


class ModelContractTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CSPSEG_RUN_MODEL_TEST") == "1", "large model smoke test")
    def test_forward_shape(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CSPSeg(4, 9, (224, 224), uni_weights=None).to(device).eval()
        self.assertIs(model.encoder, model.uni_model)
        self.assertIs(model.ctu_pga, model.ctu_prior_gen)
        self.assertIs(model.multi_scale_decoder, model.decoder)
        self.assertIsInstance(model.ctu_pga, CTUPriorGuidedAttention)
        self.assertIsInstance(model.adapter.feature_pyramid, CTUFeaturePyramid)
        self.assertIsInstance(model.multi_scale_decoder, MultiScaleDecoder)
        with torch.no_grad():
            output = model(torch.randn(1, 4, 224, 224, device=device))
        self.assertEqual(tuple(output.shape), (1, 9, 224, 224))
        self.assertTrue(torch.isfinite(output).all().item())


if __name__ == "__main__":
    unittest.main()
