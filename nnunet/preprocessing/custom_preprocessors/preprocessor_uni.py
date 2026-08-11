# Copyright 2020 Division of Medical Image Computing, DKFZ, Heidelberg, Germany
# Modified by the CSP-Seg authors in 2026.
# SPDX-License-Identifier: Apache-2.0
"""CSP-Seg preprocessing for B/G/R histology images and CTU maps."""

import numpy as np

from nnunet.preprocessing.preprocessing import PreprocessorFor2D, resample_patient


class GenericPreprocessor_uni(PreprocessorFor2D):
    """Apply ImageNet normalization to B/G/R and leave CTU unchanged."""

    means = {"B": 0.406, "G": 0.456, "R": 0.485}
    stds = {"B": 0.225, "G": 0.224, "R": 0.229}

    def resample_and_normalize(self, data, target_spacing, properties, seg=None, force_separate_z=None):
        original_spacing = np.asarray(properties["original_spacing"])[self.transpose_forward]
        target_spacing = np.asarray(target_spacing).copy()
        target_spacing[0] = original_spacing[0]
        data, seg = resample_patient(
            data,
            seg,
            original_spacing,
            target_spacing,
            3,
            1,
            force_separate_z=force_separate_z,
            order_z_data=0,
            order_z_seg=0,
            separate_z_anisotropy_threshold=self.resample_separate_z_anisotropy_threshold,
        )
        if seg is not None:
            seg[seg < -1] = 0

        properties["size_after_resampling"] = data[0].shape
        properties["spacing_after_resampling"] = target_spacing
        schemes = self.normalization_scheme_per_modality
        if len(schemes) != len(data):
            raise ValueError("The normalization scheme must define one entry per modality")

        for channel, scheme in enumerate(schemes):
            if scheme in self.means:
                values = data[channel].astype(np.float32) / 255.0
                data[channel] = (values - self.means[scheme]) / self.stds[scheme]
            elif scheme == "ctu":
                data[channel] = data[channel].astype(np.float32, copy=False)
            else:
                raise ValueError(f"Unsupported CSP-Seg normalization scheme: {scheme!r}")
        return data, seg, properties
