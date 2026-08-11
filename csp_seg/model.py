# SPDX-License-Identifier: MIT
"""CSP-Seg network architecture.

The network consumes four channels ordered as B, G, R and CTU and produces
full-resolution semantic segmentation logits.
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from nnunet.network_architecture.neural_network import SegmentationNetwork


UNI_PATCH_SIZE = 16
UNI_EMBED_DIM = 1024
UNI_FEATURE_BLOCKS = (5, 11, 17, 23)
CTU_ADAPTER_STAGES = ((0, 3), (4, 7), (8, 11), (12, 15), (16, 19), (20, 23))
CTU_PGA_ALPHA = 2
CTU_PGA_BETA = 4
CROSS_STAGE_PROMPT_WEIGHT = 0.5


def _choose_gn_groups(num_channels: int, max_groups: int = 32) -> int:
    """Return the largest valid GroupNorm group count up to ``max_groups``."""
    max_groups = min(max_groups, num_channels)
    for num_groups in range(max_groups, 0, -1):
        if num_channels % num_groups == 0:
            return num_groups
    return 1


def make_group_norm(num_channels: int) -> nn.GroupNorm:
    """Create GroupNorm with a group count that divides ``num_channels``."""
    return nn.GroupNorm(num_groups=_choose_gn_groups(num_channels), num_channels=num_channels)


class CTUPriorGuidedAttention(nn.Module):
    """Generate the CTU-derived negative bias used by CTU-PGA."""

    def __init__(self, num_heads: int, alpha: float, beta: float):
        super().__init__()
        # ``weight`` and ``decay`` retain their legacy names for checkpoint compatibility.
        self.weight = nn.Parameter(torch.ones(1, 1, 1), requires_grad=True)
        normalized_head_position = torch.arange(num_heads, dtype=torch.float) / float(num_heads)
        decay_exponent = alpha + beta * normalized_head_position
        retained_affinity = torch.exp2(-decay_exponent)
        decay = torch.log1p(-retained_affinity)
        self.register_buffer("decay", decay)

    @property
    def guidance_strength(self) -> nn.Parameter:
        """Semantic alias for the learnable CTU-PGA scale ``weight``."""
        return self.weight

    @property
    def head_decay(self) -> torch.Tensor:
        """Semantic alias for the fixed per-head negative decay ``decay``."""
        return self.decay

    def _build_attention_bias(self, ctu_grid: torch.Tensor) -> torch.Tensor:
        """Return a CTU-PGA bias with shape ``[B, heads, HW, HW]``."""
        batch_size, _, grid_height, grid_width = ctu_grid.shape
        depth_tokens = ctu_grid.reshape(batch_size, grid_height * grid_width, 1)
        depth_difference = depth_tokens[:, :, None, :] - depth_tokens[:, None, :, :]
        depth_difference = depth_difference.abs().sum(dim=-1)

        # Normalize and map the pairwise differences to [0, 1].
        flat_difference = depth_difference.view(batch_size, -1)
        mean = flat_difference.mean(dim=1).view(batch_size, 1, 1)
        std = flat_difference.std(dim=1, unbiased=False).view(batch_size, 1, 1)
        eps = 1e-6
        normalized_difference = (depth_difference - mean) / (std + eps)
        structural_difference = torch.sigmoid(normalized_difference)

        return structural_difference.unsqueeze(1) * self.head_decay[None, :, None, None]

    def forward(
        self,
        token_grid_size: Tuple[int, int],
        ctu_map: torch.Tensor,
        patch_size: int = UNI_PATCH_SIZE,
    ) -> torch.Tensor:
        """Pool CTU values onto the ``(patch_h, patch_w)`` ViT grid."""
        del token_grid_size  # The pooled CTU tensor determines the token-grid shape.
        pooled_ctu = F.avg_pool2d(
            ctu_map,
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
        )
        attention_bias = self._build_attention_bias(pooled_ctu)
        return self.guidance_strength * attention_bias


class CTUFeaturePyramid(nn.Module):
    """Encode RGB and CTU inputs as 1/8, 1/16, and 1/32 prior tokens."""

    def __init__(self, base_channels: int = 64, embed_dim: int = UNI_EMBED_DIM):
        super().__init__()
        self.embed_dim = embed_dim
        self.stem_rgb = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            make_group_norm(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                base_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            make_group_norm(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                base_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            make_group_norm(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stem_ctu = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            make_group_norm(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                base_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            make_group_norm(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                base_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False
            ),
            make_group_norm(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.fuse_conv5 = nn.Conv2d(
            base_channels, base_channels, kernel_size=5, stride=1, padding=2, bias=True
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                base_channels, 2 * base_channels, kernel_size=3, stride=2, padding=1, bias=False
            ),
            make_group_norm(2 * base_channels),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                2 * base_channels,
                4 * base_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            make_group_norm(4 * base_channels),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(
                4 * base_channels,
                4 * base_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            make_group_norm(4 * base_channels),
            nn.ReLU(inplace=True),
        )
        self.out_8 = nn.Conv2d(2 * base_channels, embed_dim, kernel_size=1, bias=True)
        self.out_16 = nn.Conv2d(4 * base_channels, embed_dim, kernel_size=1, bias=True)
        self.out_32 = nn.Conv2d(4 * base_channels, embed_dim, kernel_size=1, bias=True)

    @property
    def eighth_scale_encoder(self) -> nn.Module:
        return self.conv2

    @property
    def sixteenth_scale_encoder(self) -> nn.Module:
        return self.conv3

    @property
    def thirty_second_scale_encoder(self) -> nn.Module:
        return self.conv4

    @property
    def eighth_scale_projection(self) -> nn.Module:
        return self.out_8

    @property
    def sixteenth_scale_projection(self) -> nn.Module:
        return self.out_16

    @property
    def thirty_second_scale_projection(self) -> nn.Module:
        return self.out_32

    def forward(self, rgb_image: torch.Tensor, ctu_map: torch.Tensor):
        batch_size = rgb_image.shape[0]
        rgb_features = self.stem_rgb(rgb_image)
        ctu_features = self.stem_ctu(ctu_map)
        fused_quarter = self.fuse_conv5(rgb_features + ctu_features)
        features_eighth = self.eighth_scale_encoder(fused_quarter)
        features_sixteenth = self.sixteenth_scale_encoder(features_eighth)
        features_thirty_second = self.thirty_second_scale_encoder(features_sixteenth)

        tokens_eighth = (
            self.eighth_scale_projection(features_eighth)
            .view(batch_size, self.embed_dim, -1)
            .transpose(1, 2)
        )
        tokens_sixteenth = (
            self.sixteenth_scale_projection(features_sixteenth)
            .view(batch_size, self.embed_dim, -1)
            .transpose(1, 2)
        )
        tokens_thirty_second = (
            self.thirty_second_scale_projection(features_thirty_second)
            .view(batch_size, self.embed_dim, -1)
            .transpose(1, 2)
        )
        return tokens_eighth, tokens_sixteenth, tokens_thirty_second


class CrossStagePromptFusion(nn.Module):
    """Accumulate current and previous CTU prompts with fixed equal weights."""

    def __init__(self, current_weight: float = CROSS_STAGE_PROMPT_WEIGHT):
        super().__init__()
        self.current_weight = current_weight

    def forward(
        self,
        current_prompt: torch.Tensor,
        previous_prompt: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.current_weight * current_prompt
            + (1.0 - self.current_weight) * previous_prompt
        )


class CTUAdapter(nn.Module):
    """Inject multi-scale CTU-aware prompts into six UNI encoder stages."""

    def __init__(
        self,
        embed_dim: int = UNI_EMBED_DIM,
        base_channels: int = 64,
        num_heads: int = 8,
        stage_ranges=CTU_ADAPTER_STAGES,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.stage_ranges = stage_ranges
        # Keep ``spm`` and ``grus`` as registered names for legacy state_dict keys.
        self.spm = CTUFeaturePyramid(base_channels=base_channels, embed_dim=embed_dim)
        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.q_norm = nn.LayerNorm(embed_dim)
        self.feat_norm = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.gamma = nn.ParameterList(
            [nn.Parameter(torch.zeros(embed_dim)) for _ in range(len(stage_ranges))]
        )
        self.grus = nn.ModuleList(
            [CrossStagePromptFusion() for _ in range(len(stage_ranges) - 1)]
        )
        nn.init.normal_(self.level_embed, std=0.02)

    @property
    def feature_pyramid(self) -> CTUFeaturePyramid:
        """Semantic alias for the legacy registered attribute ``spm``."""
        return self.spm

    @property
    def prompt_fusion_blocks(self) -> nn.ModuleList:
        """Semantic alias for the legacy registered attribute ``grus``."""
        return self.grus

    def build_prior_tokens(self, rgb_image: torch.Tensor, ctu_map: torch.Tensor) -> torch.Tensor:
        scale_tokens = self.feature_pyramid(rgb_image, ctu_map)
        scale_tokens = tuple(
            tokens + self.level_embed[level_index]
            for level_index, tokens in enumerate(scale_tokens)
        )
        return torch.cat(scale_tokens, dim=1)

    def inject_stage_prompt(
        self,
        patch_tokens: torch.Tensor,
        prior_tokens: torch.Tensor,
        accumulated_prompt: Optional[torch.Tensor],
        stage_index: int,
    ):
        query_tokens = self.q_norm(patch_tokens)
        normalized_prior_tokens = self.feat_norm(prior_tokens)
        current_prompt, _ = self.cross_attn(
            query=query_tokens,
            key=normalized_prior_tokens,
            value=normalized_prior_tokens,
        )
        current_prompt = current_prompt * self.gamma[stage_index]
        if accumulated_prompt is None:
            accumulated_prompt = current_prompt
        else:
            accumulated_prompt = self.prompt_fusion_blocks[stage_index - 1](
                current_prompt, accumulated_prompt
            )
        patch_tokens = patch_tokens + accumulated_prompt
        return patch_tokens, accumulated_prompt


def extract_intermediate_features(
    encoder: nn.Module,
    inputs: torch.Tensor,
    image_size: Tuple[int, int],
    patch_size: int,
    block_indices: Union[int, Sequence[int]] = 1,
    reshape: bool = False,
    return_prefix_tokens: bool = False,
    normalize: bool = False,
    adapter: Optional[CTUAdapter] = None,
    ctu_pga: Optional[CTUPriorGuidedAttention] = None,
):
    """Extract selected UNI features while applying CTU-Adapter and CTU-PGA."""
    outputs = _forward_uni_with_ctu_guidance(
        encoder,
        inputs,
        block_indices,
        patch_size=patch_size,
        adapter=adapter,
        ctu_pga=ctu_pga,
    )
    if normalize:
        outputs = [encoder.norm(output) for output in outputs]
    prefix_tokens = [output[:, : encoder.num_prefix_tokens] for output in outputs]
    outputs = [output[:, encoder.num_prefix_tokens :] for output in outputs]

    if reshape:
        outputs = [
            output.reshape(
                inputs.shape[0],
                image_size[0] // patch_size,
                image_size[1] // patch_size,
                -1,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
            for output in outputs
        ]

    if return_prefix_tokens:
        return tuple(zip(outputs, prefix_tokens))
    return tuple(outputs)


def _forward_uni_with_ctu_guidance(
    encoder: nn.Module,
    inputs: torch.Tensor,
    block_indices: Union[int, Sequence[int]] = 1,
    patch_size: int = UNI_PATCH_SIZE,
    adapter: Optional[CTUAdapter] = None,
    ctu_pga: Optional[CTUPriorGuidedAttention] = None,
):
    outputs = []
    num_blocks = len(encoder.blocks)
    take_indices = set(
        range(num_blocks - block_indices, num_blocks)
        if isinstance(block_indices, int)
        else block_indices
    )

    ctu_map = inputs[:, -1:, :, :]
    rgb_image = inputs[:, :-1, :, :]

    patch_embeddings = encoder.patch_embed(rgb_image)
    tokens = encoder._pos_embed(patch_embeddings)
    tokens = encoder.patch_drop(tokens)
    class_token = tokens[:, :1, :]
    patch_tokens = encoder.norm_pre(tokens[:, 1:, :])

    _, _, image_height, image_width = ctu_map.shape
    token_grid_size = (image_height // patch_size, image_width // patch_size)

    prior_tokens = None
    if adapter is not None:
        prior_tokens = adapter.build_prior_tokens(rgb_image, ctu_map)

    attention_bias = None
    if ctu_pga is not None:
        attention_bias = ctu_pga(token_grid_size, ctu_map, patch_size=patch_size)

    stage_starts = [stage_range[0] for stage_range in adapter.stage_ranges] if adapter else []
    stage_index = 0
    accumulated_prompt = None

    for block_index, transformer_block in enumerate(encoder.blocks):
        if block_index in stage_starts and adapter is not None and prior_tokens is not None:
            patch_tokens, accumulated_prompt = adapter.inject_stage_prompt(
                patch_tokens,
                prior_tokens,
                accumulated_prompt,
                stage_index,
            )
            stage_index += 1
        attention_output = _apply_ctu_prior_guided_attention(
            transformer_block.norm1(patch_tokens),
            transformer_block.attn,
            attention_bias,
            token_grid_size,
        )
        patch_tokens = patch_tokens + transformer_block.drop_path1(
            transformer_block.ls1(attention_output)
        )
        patch_tokens = patch_tokens + transformer_block.drop_path2(
            transformer_block.ls2(transformer_block.mlp(transformer_block.norm2(patch_tokens)))
        )
        if block_index in take_indices:
            outputs.append(torch.cat([class_token, patch_tokens], dim=1))
    return outputs


def _apply_ctu_prior_guided_attention(
    tokens: torch.Tensor,
    attention_module: nn.Module,
    attention_bias: Optional[torch.Tensor],
    token_grid_size: Tuple[int, int],
) -> torch.Tensor:
    """Apply UNI self-attention with an optional CTU-PGA negative bias."""
    batch_size, num_tokens, embed_dim = tokens.shape

    if attention_bias is None:
        qkv = attention_module.qkv(tokens).reshape(
            batch_size, num_tokens, 3, attention_module.num_heads, attention_module.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attention_module.q_norm(q), attention_module.k_norm(k)
        q = q * attention_module.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = attention_module.attn_drop(attn)
        tokens = attn @ v
        tokens = tokens.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        tokens = attention_module.proj(tokens)
        tokens = attention_module.proj_drop(tokens)
    else:
        grid_height, grid_width = token_grid_size
        if grid_height * grid_width != num_tokens:
            qkv = attention_module.qkv(tokens).reshape(
                batch_size,
                num_tokens,
                3,
                attention_module.num_heads,
                attention_module.head_dim,
            ).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attention_module.q_norm(q), attention_module.k_norm(k)
            q = q * attention_module.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = attention_module.attn_drop(attn)
            tokens = attn @ v
            tokens = tokens.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
            tokens = attention_module.proj(tokens)
            tokens = attention_module.proj_drop(tokens)
            return tokens

        qkv = attention_module.qkv(tokens).reshape(
            batch_size, num_tokens, 3, attention_module.num_heads, attention_module.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attention_module.q_norm(q), attention_module.k_norm(k)

        q = q.view(
            batch_size,
            attention_module.num_heads,
            grid_height,
            grid_width,
            attention_module.head_dim,
        ).flatten(2, 3)
        k = k.view(
            batch_size,
            attention_module.num_heads,
            grid_height,
            grid_width,
            attention_module.head_dim,
        ).flatten(2, 3)
        v = v.view(
            batch_size,
            attention_module.num_heads,
            grid_height,
            grid_width,
            attention_module.head_dim,
        ).flatten(2, 3)

        q = q * attention_module.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn + attention_bias
        attn = attn.softmax(dim=-1)
        attn = attention_module.attn_drop(attn)
        tokens = attn @ v
        tokens = tokens.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        tokens = attention_module.proj(tokens)
        tokens = attention_module.proj_drop(tokens)

    return tokens


class ConvBlock2D(nn.Module):
    """Two-layer 2D residual convolution block."""

    def __init__(self, in_ch, out_ch, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            make_group_norm(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            make_group_norm(out_ch),
            nn.ReLU(inplace=True),
        )
        self.proj = None
        if in_ch != out_ch:
            self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        identity = x
        out = self.conv(x)
        if self.proj is not None:
            identity = self.proj(identity)
        return out + identity


class PatchExpandBlock2D(nn.Module):
    """Project ViT patch tokens and progressively upsample them."""

    def __init__(self, in_ch, out_ch, num_upsample: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        blocks = []
        for _ in range(num_upsample):
            blocks.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            blocks.append(ConvBlock2D(out_ch, out_ch))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.proj(x)
        x = self.blocks(x)
        return x


class UpBlock2D(nn.Module):
    """UNet-style upsampling block with an optional skip connection."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.skip_ch = skip_ch
        # A zero-width skip disables the skip connection.
        self.conv = ConvBlock2D(in_ch + skip_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.upsample(x)
        # Align spatial sizes when integer rounding differs.
        if skip is not None and self.skip_ch > 0:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class MultiScaleDecoder(nn.Module):
    """Decode features from UNI blocks 6, 12, 18, and 24."""

    def __init__(self, out_ch, img_size, patch_size, embedding_dim, feature_size: int = 32):
        super().__init__()
        self.out_ch = out_ch
        self.img_size = img_size
        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        self.feature_size = feature_size
        self.hidden_size = embedding_dim

        # Build 1/2, 1/4, and 1/8 skip features from 1/16 ViT tokens.
        self.encoder2 = PatchExpandBlock2D(
            self.hidden_size, self.feature_size * 2, num_upsample=3
        )
        self.encoder3 = PatchExpandBlock2D(
            self.hidden_size, self.feature_size * 4, num_upsample=2
        )
        self.encoder4 = PatchExpandBlock2D(
            self.hidden_size, self.feature_size * 8, num_upsample=1
        )

        # Decode from paper block 24 (zero-indexed block 23) and fuse skip features.
        self.decoder5 = UpBlock2D(
            self.hidden_size, self.feature_size * 8, self.feature_size * 8
        )
        self.decoder4 = UpBlock2D(
            self.feature_size * 8, self.feature_size * 4, self.feature_size * 4
        )
        self.decoder3 = UpBlock2D(
            self.feature_size * 4, self.feature_size * 2, self.feature_size * 2
        )
        # The final upsampling stage has no full-resolution skip.
        self.decoder2 = UpBlock2D(self.feature_size * 2, 0, self.feature_size)  # 1/2 -> 1

        # Per-pixel class logits.
        self.out_conv = nn.Conv2d(self.feature_size, self.out_ch, kernel_size=1)

    @property
    def half_scale_skip_branch(self) -> nn.Module:
        return self.encoder2

    @property
    def quarter_scale_skip_branch(self) -> nn.Module:
        return self.encoder3

    @property
    def eighth_scale_skip_branch(self) -> nn.Module:
        return self.encoder4

    @property
    def upsample_to_eighth(self) -> nn.Module:
        return self.decoder5

    @property
    def upsample_to_quarter(self) -> nn.Module:
        return self.decoder4

    @property
    def upsample_to_half(self) -> nn.Module:
        return self.decoder3

    @property
    def upsample_to_full(self) -> nn.Module:
        return self.decoder2

    @property
    def segmentation_head(self) -> nn.Module:
        return self.out_conv

    def _tokens_to_feature_map(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Restore ``[B, N, C]`` patch tokens to a 2D feature map."""
        batch_size, num_tokens, embed_dim = patch_tokens.shape
        grid_height = self.img_size[0] // self.patch_size
        grid_width = max(1, num_tokens // grid_height)
        return (
            patch_tokens.view(batch_size, grid_height, grid_width, embed_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    def forward(
        self,
        features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Decode the four ViT patch-token tensors into segmentation logits."""
        if len(features) != 4:
            raise ValueError("features must contain UNI blocks 6, 12, 18, and 24")
        block6_tokens, block12_tokens, block18_tokens, block24_tokens = features

        half_scale_skip = self.half_scale_skip_branch(
            self._tokens_to_feature_map(block6_tokens)
        )
        quarter_scale_skip = self.quarter_scale_skip_branch(
            self._tokens_to_feature_map(block12_tokens)
        )
        eighth_scale_skip = self.eighth_scale_skip_branch(
            self._tokens_to_feature_map(block18_tokens)
        )

        bottleneck = self._tokens_to_feature_map(block24_tokens)

        decoded_eighth = self.upsample_to_eighth(bottleneck, eighth_scale_skip)
        decoded_quarter = self.upsample_to_quarter(decoded_eighth, quarter_scale_skip)
        decoded_half = self.upsample_to_half(decoded_quarter, half_scale_skip)
        decoded_full = self.upsample_to_full(decoded_half)

        return self.segmentation_head(decoded_full)


class CSPSeg(SegmentationNetwork):
    """Codec-derived Structural Prior-guided Segmentation network."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        img_size: Tuple[int, int],
        uni_weights: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.conv_op = nn.Conv2d
        self.num_classes = out_ch
        self.in_ch = in_ch
        self.out_ch = out_ch
        if in_ch != 4:
            raise ValueError(f"CSP-Seg expects four input channels (B/G/R/CTU), got {in_ch}")
        self.img_size = tuple(int(i) for i in img_size)
        self.patch_size = UNI_PATCH_SIZE
        self.embedding_dim = UNI_EMBED_DIM
        # Registered attribute names are retained so legacy checkpoints load strictly.
        self.uni_model = timm.create_model(
            "vit_large_patch16_224",
            img_size=224,
            patch_size=self.patch_size,
            init_values=1e-5,
            num_classes=0,
            dynamic_img_size=True,
        )
        if uni_weights is not None:
            weights_path = Path(uni_weights).expanduser()
            if not weights_path.is_file():
                raise FileNotFoundError(f"UNI weights not found: {weights_path}")
            state_dict = torch.load(str(weights_path), map_location="cpu")
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            self.uni_model.load_state_dict(state_dict, strict=True)
        for param in self.uni_model.parameters():
            param.requires_grad = False
        for parameter_name, parameter in self.uni_model.named_parameters():
            if "pos_embed" in parameter_name:
                parameter.requires_grad = True

        self.ctu_prior_gen = CTUPriorGuidedAttention(
            num_heads=self.uni_model.blocks[0].attn.num_heads,
            alpha=CTU_PGA_ALPHA,
            beta=CTU_PGA_BETA,
        )
        self.adapter = CTUAdapter(
            embed_dim=self.embedding_dim,
            base_channels=64,
            num_heads=8,
            stage_ranges=CTU_ADAPTER_STAGES,
        )
        self.decoder = MultiScaleDecoder(
            out_ch,
            self.img_size,
            self.patch_size,
            self.embedding_dim,
        )

    @property
    def encoder(self) -> nn.Module:
        """Semantic alias for the legacy registered attribute ``uni_model``."""
        return self.uni_model

    @property
    def ctu_pga(self) -> CTUPriorGuidedAttention:
        """Semantic alias for the legacy registered attribute ``ctu_prior_gen``."""
        return self.ctu_prior_gen

    @property
    def multi_scale_decoder(self) -> MultiScaleDecoder:
        """Semantic alias for the registered attribute ``decoder``."""
        return self.decoder

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = extract_intermediate_features(
            self.encoder,
            inputs,
            self.img_size,
            patch_size=self.patch_size,
            block_indices=UNI_FEATURE_BLOCKS,
            reshape=False,
            return_prefix_tokens=False,
            normalize=True,
            adapter=self.adapter,
            ctu_pga=self.ctu_pga,
        )
        return self.multi_scale_decoder(features)
