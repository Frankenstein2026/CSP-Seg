import unittest

import torch

from csp_seg.model import (
    CTUFeaturePyramid,
    CTUPriorGuidedAttention,
    CrossStagePromptFusion,
    MultiScaleDecoder,
)


class PaperComponentContractTest(unittest.TestCase):
    def test_ctu_pga_bias_shape_and_sign(self):
        module = CTUPriorGuidedAttention(num_heads=4, alpha=2, beta=4)
        head_indices = torch.arange(4, dtype=torch.float32)
        legacy_decay = torch.log(1 - 2 ** (-2 - 4 * head_indices / 4))
        torch.testing.assert_close(module.head_decay, legacy_decay)
        ctu_map = torch.arange(64 * 64, dtype=torch.float32).view(1, 1, 64, 64)
        bias = module((4, 4), ctu_map, patch_size=16)
        self.assertEqual(tuple(bias.shape), (1, 4, 16, 16))
        self.assertTrue(torch.isfinite(bias).all().item())
        self.assertTrue((bias <= 0).all().item())

    def test_ctu_feature_pyramid_scales(self):
        module = CTUFeaturePyramid(base_channels=8, embed_dim=32).eval()
        with torch.no_grad():
            features = module(
                torch.randn(1, 3, 64, 64),
                torch.randint(0, 7, (1, 1, 64, 64), dtype=torch.float32),
            )
        self.assertEqual(
            [tuple(feature.shape) for feature in features],
            [
                (1, 64, 32),
                (1, 16, 32),
                (1, 4, 32),
            ],
        )

    def test_cross_stage_prompt_fusion_is_equal_weighted(self):
        module = CrossStagePromptFusion()
        current = torch.full((1, 2, 8), 2.0)
        previous = torch.zeros_like(current)
        torch.testing.assert_close(module(current, previous), torch.ones_like(current))

    def test_multi_scale_decoder_output_shape(self):
        decoder = MultiScaleDecoder(
            out_ch=9,
            img_size=(64, 64),
            patch_size=16,
            embedding_dim=32,
            feature_size=8,
        ).eval()
        features = tuple(torch.randn(1, 16, 32) for _ in range(4))
        with torch.no_grad():
            logits = decoder(features)
        self.assertEqual(tuple(logits.shape), (1, 9, 64, 64))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == "__main__":
    unittest.main()
