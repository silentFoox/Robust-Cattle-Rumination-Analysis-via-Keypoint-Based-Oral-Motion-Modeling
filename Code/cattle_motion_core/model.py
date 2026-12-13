"""MMPose integration for the seven-keypoint cattle pose model.

The backbone, head, and dataset are registered with OpenMMLab. The upstream
RTMCCHead supplies loss, decoding, and flip-test prediction. The corresponding
response-fusion operation is also available separately in fusion.py.
"""

from __future__ import annotations

from typing import Tuple

import torch
from mmdet.models.backbones import CSPNeXt
from mmpose.datasets.datasets.base import BaseCocoStyleDataset
from mmpose.models.heads import RTMCCHead
from mmpose.registry import DATASETS, MODELS
from torch import Tensor

from .modules import (
    EVCBlockPositiveInit,
    SLSKblock,
    SLSKblockChannelAdaptiveResidual,
)

__all__ = [
    "CSPNeXtSCRCPositiveInit",
    "RTMCCHeadSLSKChannelAdaptive",
    "Cattle7Dataset",
]


class RTMCCHeadSLSK(RTMCCHead):
    """RTMCC head with SLSK applied to the seven output heatmaps."""

    def __init__(self, *args, out_channels: int, **kwargs):
        super().__init__(*args, out_channels=out_channels, **kwargs)
        self.slsk = SLSKblock(out_channels)

    def forward(self, feats: Tuple[Tensor]) -> Tuple[Tensor, Tensor]:
        feats = feats[-1]
        feats = self.final_layer(feats)
        feats = self.slsk(feats)
        feats = torch.flatten(feats, 2)
        feats = self.mlp(feats)
        feats = self.gau(feats)
        return self.cls_x(feats), self.cls_y(feats)


@MODELS.register_module()
class CSPNeXtSCRCPositiveInit(CSPNeXt):
    """CSPNeXt with SCRC-ResBlock at stage 4."""

    def __init__(self, *args, **kwargs):
        arch = kwargs.get("arch", "P5")
        if arch != "P5":
            raise ValueError("The reconstructed paper backbone only supports arch='P5'")
        super().__init__(*args, **kwargs)
        final_stage = getattr(self, "stage4")
        channels = final_stage[0].conv.out_channels
        final_stage[-1] = EVCBlockPositiveInit(channels, channels)


@MODELS.register_module()
class RTMCCHeadSLSKChannelAdaptive(RTMCCHeadSLSK):
    """RTMCC head with bounded channel-wise residual SLSK gates."""

    def __init__(
        self,
        *args,
        out_channels: int,
        max_residual_scale: float = 0.10,
        init_residual_scale: float = 0.02,
        **kwargs,
    ):
        super().__init__(*args, out_channels=out_channels, **kwargs)
        self.slsk = SLSKblockChannelAdaptiveResidual(
            out_channels,
            max_residual_scale=max_residual_scale,
            init_residual_scale=init_residual_scale,
        )


@DATASETS.register_module()
class Cattle7Dataset(BaseCocoStyleDataset):
    METAINFO = {
        "dataset_name": "cattle",
        "paper_info": {
            "author": "Historical cattle-mouth dataset",
            "title": "Key points of cattle mouth",
            "year": "2023",
        },
        "keypoint_info": {
            0: {
                "name": "left_nostril",
                "id": 0,
                "color": [51, 153, 255],
                "type": "",
                "swap": "right_nostril",
            },
            1: {
                "name": "left_lip",
                "id": 1,
                "color": [51, 153, 255],
                "type": "",
                "swap": "right_lip",
            },
            2: {
                "name": "left_chin",
                "id": 2,
                "color": [51, 153, 255],
                "type": "",
                "swap": "right_chin",
            },
            3: {
                "name": "right_nostril",
                "id": 3,
                "color": [51, 153, 255],
                "type": "",
                "swap": "left_nostril",
            },
            4: {
                "name": "right_lip",
                "id": 4,
                "color": [51, 153, 255],
                "type": "",
                "swap": "left_lip",
            },
            5: {
                "name": "right_chin",
                "id": 5,
                "color": [0, 255, 0],
                "type": "",
                "swap": "left_chin",
            },
            6: {
                "name": "nose",
                "id": 6,
                "color": [255, 128, 0],
                "type": "",
                "swap": "",
            },
        },
        "skeleton_info": {
            0: {
                "link": ("left_nostril", "left_chin"),
                "id": 0,
                "color": [0, 255, 0],
            },
            1: {
                "link": ("left_lip", "left_chin"),
                "id": 1,
                "color": [0, 255, 0],
            },
            2: {
                "link": ("nose", "left_chin"),
                "id": 2,
                "color": [255, 128, 0],
            },
            3: {
                "link": ("right_nostril", "right_chin"),
                "id": 3,
                "color": [255, 128, 0],
            },
            4: {
                "link": ("right_lip", "right_chin"),
                "id": 4,
                "color": [51, 153, 255],
            },
        },
        "joint_weights": [1.0, 1.0, 1.5, 1.0, 1.0, 1.5, 1.0],
        "sigmas": [0.026, 0.025, 0.025, 0.025, 0.025, 0.025, 0.025],
    }
