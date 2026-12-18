import torch

import torch.nn as nn

import torch.nn.functional as F

from Network.ShuffleNet.ShuffleNetwork import ShuffleNetFeatures

from Network.PVT.PVT_Network import pvt_tiny

from Network.Mynetwork.CCAttention import BiModalRCCAModule


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, p=0.1):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
        )

    def forward(self, x):
        return self.conv(x)


class SARConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, sar_pre, sar_post):
        x = torch.cat([sar_pre, sar_post], dim=1)
        return self.conv(x)


class AttentionFusion(nn.Module):
    def __init__(self, in_chans):
        super(AttentionFusion, self).__init__()
        self.Conv1x1 = nn.Conv2d(in_chans, 1, kernel_size=1)

    def forward(self, cnn_feat, pvt_feat):
        pvt_up = F.interpolate(
            pvt_feat, size=cnn_feat.shape[2:], mode="bilinear", align_corners=False
        )
        spatial_att_map = self.Conv1x1(pvt_up)
        spatial_att_map = torch.sigmoid(spatial_att_map)
        return cnn_feat * (1 + spatial_att_map)


class SAR_CNN_PVT(nn.Module):
    def __init__(self, in_chans=1):
        super().__init__()
        self.cnn_encoder = ShuffleNetFeatures(
            in_chans=2, groups=4, num_layers=[4, 8, 4], num_channels=[64, 160, 256]
        )
        self.pvt_encoder = pvt_tiny(in_chans=in_chans)

        self.fuse1 = AttentionFusion(in_chans=32)
        self.fuse2 = AttentionFusion(in_chans=64)
        self.fuse3 = AttentionFusion(in_chans=160)
        self.fuse4 = AttentionFusion(in_chans=256)

    def forward(self, x):
        cnn_feats = self.cnn_encoder(x)
        pvt_feats = self.pvt_encoder(x)

        f1 = self.fuse1(cnn_feats[0], pvt_feats[0])
        f2 = self.fuse2(cnn_feats[1], pvt_feats[1])
        f3 = self.fuse3(cnn_feats[2], pvt_feats[2])
        f4 = self.fuse4(cnn_feats[3], pvt_feats[3])

        return [f1, f2, f3, f4]


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(288, 160)
        self.up2 = nn.ConvTranspose2d(160, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(64, 32)
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x4, x3, x2, x1):
        x = self.up1(x4)
        x = self.dec1(torch.cat([x, x3], dim=1))
        x = self.up2(x)
        x = self.dec2(torch.cat([x, x2], dim=1))
        x = self.up3(x)
        x = self.dec3(torch.cat([x, x1], dim=1))
        x = self.out_conv(x)
        return x


class SiameseSAR_OptChangeNet_final(nn.Module):
    def __init__(self, opt_channels=4, sar_channels=2):
        super().__init__()
        self.opt_encoder = ShuffleNetFeatures(in_chans=opt_channels)
        self.sar_encoder = SAR_CNN_PVT(in_chans=sar_channels)

        self.sarconv4 = SARConv(256 * 2, 256)
        self.sarconv3 = SARConv(160 * 2, 160)
        self.sarconv2 = SARConv(64 * 2, 64)
        self.sarconv1 = SARConv(32 * 2, 32)

        self.fuse4 = BiModalRCCAModule(in_channels=256)
        self.fuse3 = BiModalRCCAModule(in_channels=160)
        self.fuse2 = BiModalRCCAModule(in_channels=64)
        self.fuse1 = BiModalRCCAModule(in_channels=32)

        self.decoder = Decoder()

    def forward(self, opt, sar_pre, sar_post):
        optf = self.opt_encoder(opt)
        sarf_pre = self.sar_encoder(sar_pre)
        sarf_post = self.sar_encoder(sar_post)

        x4 = self.fuse4(optf[3], sarf_pre[3])
        x4 = self.sarconv4(x4, sarf_post[3])

        x3 = self.fuse3(optf[2], sarf_pre[2])
        x3 = self.sarconv3(x3, sarf_post[2])

        x2 = self.fuse2(optf[1], sarf_pre[1])
        x2 = self.sarconv2(x2, sarf_post[1])

        x1 = self.fuse1(optf[0], sarf_pre[0])
        x1 = self.sarconv1(x1, sarf_post[0])

        out = self.decoder(x4, x3, x2, x1)
        return out
