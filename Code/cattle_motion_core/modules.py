"""SCRC and SLSK modules and their PyTorch building blocks.

Class and parameter names support loading existing model checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "GroupBatchnorm2d", "SRU", "CRU", "ScConv", "BaseConv", "DWConv",
    "EVCBlock", "SLSKblock", "GroupBatchnorm2dPositiveInit",
    "SRUPositiveInit", "ScConvPositiveInit", "EVCBlockPositiveInit",
    "SLSKblockChannelAdaptiveResidual",
]


class GroupBatchnorm2d(nn.Module):
    def __init__(self, c_num: int, group_num: int = 16, eps: float = 1e-10):
        super().__init__()
        assert c_num >= group_num
        self.group_num = group_num
        self.weight = nn.Parameter(torch.randn(c_num, 1, 1))
        self.bias = nn.Parameter(torch.zeros(c_num, 1, 1))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        n, c, h, w = x.size()
        grouped = x.view(n, self.group_num, -1)
        mean = grouped.mean(dim=2, keepdim=True)
        std = grouped.std(dim=2, keepdim=True)
        grouped = (grouped - mean) / (std + self.eps)
        return grouped.view(n, c, h, w) * self.weight + self.bias


class SRU(nn.Module):
    def __init__(
        self,
        oup_channels: int,
        group_num: int = 16,
        gate_treshold: float = 0.5,
        torch_gn: bool = False,
    ):
        super().__init__()
        self.gn = (
            nn.GroupNorm(num_channels=oup_channels, num_groups=group_num)
            if torch_gn
            else GroupBatchnorm2d(c_num=oup_channels, group_num=group_num)
        )
        self.gate_treshold = gate_treshold
        self.sigomid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        gn_x = self.gn(x)
        w_gamma = self.gn.weight / torch.sum(self.gn.weight)
        w_gamma = w_gamma.view(1, -1, 1, 1)
        reweights = self.sigomid(gn_x * w_gamma)
        x_1 = (reweights >= self.gate_treshold) * gn_x
        x_2 = (reweights < self.gate_treshold) * gn_x
        x_11, x_12 = torch.split(x_1, x_1.size(1) // 2, dim=1)
        x_21, x_22 = torch.split(x_2, x_2.size(1) // 2, dim=1)
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)


class CRU(nn.Module):
    def __init__(
        self,
        op_channel: int,
        alpha: float = 0.5,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
    ):
        super().__init__()
        self.up_channel = int(alpha * op_channel)
        self.low_channel = op_channel - self.up_channel
        self.squeeze1 = nn.Conv2d(
            self.up_channel, self.up_channel // squeeze_radio, 1, bias=False
        )
        self.squeeze2 = nn.Conv2d(
            self.low_channel, self.low_channel // squeeze_radio, 1, bias=False
        )
        self.GWC = nn.Conv2d(
            self.up_channel // squeeze_radio,
            op_channel,
            group_kernel_size,
            stride=1,
            padding=group_kernel_size // 2,
            groups=group_size,
        )
        self.PWC1 = nn.Conv2d(
            self.up_channel // squeeze_radio, op_channel, 1, bias=False
        )
        self.PWC2 = nn.Conv2d(
            self.low_channel // squeeze_radio,
            op_channel - self.low_channel // squeeze_radio,
            1,
            bias=False,
        )
        self.advavg = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: Tensor) -> Tensor:
        up, low = torch.split(x, [self.up_channel, self.low_channel], dim=1)
        up, low = self.squeeze1(up), self.squeeze2(low)
        y1 = self.GWC(up) + self.PWC1(up)
        y2 = torch.cat([self.PWC2(low), low], dim=1)
        output = torch.cat([y1, y2], dim=1)
        output = F.softmax(self.advavg(output), dim=1) * output
        output_1, output_2 = torch.split(output, output.size(1) // 2, dim=1)
        return output_1 + output_2


class ScConv(nn.Module):
    def __init__(
        self,
        op_channel: int,
        group_num: int = 4,
        gate_treshold: float = 0.5,
        alpha: float = 0.5,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
    ):
        super().__init__()
        self.SRU = SRU(op_channel, group_num, gate_treshold)
        self.CRU = CRU(
            op_channel,
            alpha,
            squeeze_radio,
            group_size,
            group_kernel_size,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.CRU(self.SRU(x))


class BaseConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1
    ):
        super().__init__()
        self.dconv = BaseConv(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            groups=in_channels,
        )
        self.pconv = BaseConv(in_channels, out_channels, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.pconv(self.dconv(x))


class EVCBlock(nn.Module):
    """SCRC-ResBlock used at CSPNeXt stage 4."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.norm2 = nn.BatchNorm2d(in_channels)
        self.mlp = DWConv(in_channels, out_channels, 1)
        self.scconv = ScConv(in_channels)
        self.drop_path = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.mlp(self.norm1(x)))
        x = x + self.drop_path(self.scconv(self.norm2(x)))
        return x


class SLSKblock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(
            dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3
        )
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze_channel = nn.Conv2d(2, 2, 7, padding=3)
        self.conv_squeeze_spatial = nn.Conv2d(1, 1, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)
        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)
        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        aggregation = torch.cat([avg_attn, max_attn], dim=1)
        channel_gate = self.conv_squeeze_channel(aggregation).sigmoid()
        channel_attn = (
            attn1 * channel_gate[:, 0, :, :].unsqueeze(1)
            + attn2 * channel_gate[:, 1, :, :].unsqueeze(1)
        )
        spatial_attn = torch.mean(x, dim=1, keepdim=True)
        spatial_attn = self.conv_squeeze_spatial(spatial_attn).sigmoid()
        return x * self.conv(channel_attn * spatial_attn)


class GroupBatchnorm2dPositiveInit(GroupBatchnorm2d):
    """Group normalization initialized with unit scale weights.

    The SRU forward pass uses ``weight / sum(weight)``.
    """

    def __init__(self, c_num: int, group_num: int = 16, eps: float = 1e-10):
        super().__init__(c_num, group_num, eps)
        nn.init.ones_(self.weight)


class SRUPositiveInit(SRU):
    """SRU initialized with positive normalization weights."""

    def __init__(
        self,
        oup_channels: int,
        group_num: int = 16,
        gate_treshold: float = 0.5,
        torch_gn: bool = False,
    ):
        super().__init__(oup_channels, group_num, gate_treshold, torch_gn)
        if not torch_gn:
            self.gn = GroupBatchnorm2dPositiveInit(
                c_num=oup_channels, group_num=group_num
            )


class ScConvPositiveInit(ScConv):
    """ScConv with positive normalization-weight initialization."""

    def __init__(
        self,
        op_channel: int,
        group_num: int = 4,
        gate_treshold: float = 0.5,
        alpha: float = 0.5,
        squeeze_radio: int = 2,
        group_size: int = 2,
        group_kernel_size: int = 3,
    ):
        super().__init__(
            op_channel,
            group_num,
            gate_treshold,
            alpha,
            squeeze_radio,
            group_size,
            group_kernel_size,
        )
        self.SRU = SRUPositiveInit(op_channel, group_num, gate_treshold)


class EVCBlockPositiveInit(EVCBlock):
    """SCRC-ResBlock with positive normalization-weight initialization."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(in_channels, out_channels)
        self.scconv = ScConvPositiveInit(in_channels)


class SLSKblockChannelAdaptiveResidual(SLSKblock):
    """SLSK residual modulation with one bounded scale per keypoint map."""

    def __init__(
        self,
        dim: int,
        max_residual_scale: float = 0.10,
        init_residual_scale: float = 0.02,
    ):
        super().__init__(dim)
        if not 0.0 < init_residual_scale < max_residual_scale:
            raise ValueError(
                "init_residual_scale must lie strictly between zero and "
                "max_residual_scale"
            )
        self.max_residual_scale = float(max_residual_scale)
        initial_ratio = init_residual_scale / max_residual_scale
        initial_logit = torch.log(
            torch.tensor(initial_ratio / (1.0 - initial_ratio))
        )
        self.residual_scale_logit = nn.Parameter(
            initial_logit.expand(1, dim, 1, 1).clone()
        )
        nn.init.zeros_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

    def forward(self, x: Tensor) -> Tensor:
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)
        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)
        aggregation = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(aggregation, dim=1, keepdim=True)
        max_attn, _ = torch.max(aggregation, dim=1, keepdim=True)
        channel_gate = self.conv_squeeze_channel(
            torch.cat([avg_attn, max_attn], dim=1)
        ).sigmoid()
        channel_attn = (
            attn1 * channel_gate[:, 0, :, :].unsqueeze(1)
            + attn2 * channel_gate[:, 1, :, :].unsqueeze(1)
        )
        spatial_attn = self.conv_squeeze_spatial(
            torch.mean(x, dim=1, keepdim=True)
        ).sigmoid()
        modulation = torch.tanh(self.conv(channel_attn * spatial_attn))
        scale = self.max_residual_scale * torch.sigmoid(
            self.residual_scale_logit
        )
        return x * (1.0 + scale * modulation)
