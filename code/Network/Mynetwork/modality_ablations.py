"""Six SPCF-Net input and CMCCA variants, shared by training and evaluation."""

import torch.nn as nn

from Network.Mynetwork.PVTEncoder import (
    Decoder,
    SAR_CNN_PVT,
    SARConv,
    SiameseSAR_OptChangeNet_final,
)
from Network.ShuffleNet.ShuffleNetwork import ShuffleNetFeatures


CHANNELS = (32, 64, 160, 256)
GROUP_NAMES = {
    "C1": "preSAR_postSAR",
    "C2": "preOpt_postSAR",
    "C3": "preOpt_postSAR_postSAR_cmcca",
    "C4": "pseudoOptFromPreSAR_preSAR_postSAR_cmcca",
    "E1": "preOpt_preSAR_postSAR_no_cmcca",
    "E2": "preOpt_preSAR_postSAR_cmcca",
}


class TwoInputControl(nn.Module):
    """C1 shares the SAR encoder across time. C2 uses a separate optical encoder."""

    def __init__(self, use_optical):
        super().__init__()
        self.opt_encoder = ShuffleNetFeatures(in_chans=4) if use_optical else None
        self.sar_encoder = SAR_CNN_PVT(in_chans=2)
        self.fusion = nn.ModuleList(SARConv(2 * c, c) for c in CHANNELS)
        self.decoder = Decoder()

    def forward(self, optical, sar_pre, sar_post):
        if self.opt_encoder is None:
            pre = self.sar_encoder(sar_pre)
        else:
            pre = self.opt_encoder(optical)
        post = self.sar_encoder(sar_post)
        fused = [layer(a, b) for layer, a, b in zip(self.fusion, pre, post)]
        return self.decoder(*reversed(fused))


class ThreeInputAblation(SiameseSAR_OptChangeNet_final):
    """Keep the main model's four post-SAR fusion blocks and decoder."""

    def __init__(self, group):
        super().__init__(opt_channels=4, sar_channels=2)
        self.group = group
        if group == "E1":
            # Only replace CMCCA with concat -> 1x1 conv -> BN -> ReLU.
            for level, channels in enumerate(CHANNELS, start=1):
                setattr(self, f"fuse{level}", SARConv(2 * channels, channels))

    def forward(self, optical, sar_pre, sar_post):
        # Substitutions happen after per-source standardization.
        if self.group == "C3":
            sar_pre = sar_post
        elif self.group == "C4":
            optical = sar_pre.repeat_interleave(2, dim=1)  # VV, VV, VH, VH
        return super().forward(optical, sar_pre, sar_post)


def build_ablation(group):
    if group not in GROUP_NAMES:
        raise ValueError(f"Unknown ablation group {group!r}")
    if group in ("C1", "C2"):
        return TwoInputControl(use_optical=group == "C2")
    if group == "E2":
        return SiameseSAR_OptChangeNet_final(opt_channels=4, sar_channels=2)
    return ThreeInputAblation(group)
