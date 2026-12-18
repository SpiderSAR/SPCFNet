import torch

import torch.nn as nn


def INF(B, H, W):
    return -torch.diag(torch.tensor(float("inf")).repeat(H), 0).unsqueeze(0).repeat(B * W, 1, 1)


class CrossModalCCA(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 4, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 4, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.softmax = nn.Softmax(dim=3)
        self.INF = INF
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, modal1, modal2):
        x_q = modal1
        x_kv = modal2

        B, _, H, W = x_q.size()

        proj_query = self.query_conv(x_q)
        proj_key = self.key_conv(x_kv)
        proj_value = self.value_conv(x_kv)

        # Column attention
        proj_query_H = (
            proj_query.permute(0, 3, 1, 2).contiguous().view(B * W, -1, H).permute(0, 2, 1)
        )  # (B*W,H,C)
        proj_key_H = proj_key.permute(0, 3, 1, 2).contiguous().view(B * W, -1, H)  # (B*W,C,H)
        proj_value_H = proj_value.permute(0, 3, 1, 2).contiguous().view(B * W, -1, H)  # (B*W,C,H)

        energy_H = (
            (torch.bmm(proj_query_H, proj_key_H) + self.INF(B, H, W).to(modal1.device))
            .view(B, W, H, H)
            .permute(0, 2, 1, 3)
        )  # (B,H,W,H)

        # Row attention
        proj_query_W = (
            proj_query.permute(0, 2, 1, 3).contiguous().view(B * H, -1, W).permute(0, 2, 1)
        )  # (B*H,W,C)
        proj_key_W = proj_key.permute(0, 2, 1, 3).contiguous().view(B * H, -1, W)  # (B*H,C,W)
        proj_value_W = proj_value.permute(0, 2, 1, 3).contiguous().view(B * H, -1, W)  # (B*H,C,W)

        energy_W = torch.bmm(proj_query_W, proj_key_W).view(B, H, W, W)  # (B,H,W,W)

        # Joint attention over both axes
        concate = self.softmax(torch.cat([energy_H, energy_W], 3))  # (B,H,W,H+W)

        att_H = (
            concate[:, :, :, 0:H].permute(0, 2, 1, 3).contiguous().view(B * W, H, H)
        )  # (B*W,H,H)
        att_W = concate[:, :, :, H : H + W].contiguous().view(B * H, W, W)  # (B*H,W,W)

        out_H = (
            torch.bmm(proj_value_H, att_H.permute(0, 2, 1)).view(B, W, -1, H).permute(0, 2, 3, 1)
        )  # (B,C,H,W)
        out_W = (
            torch.bmm(proj_value_W, att_W.permute(0, 2, 1)).view(B, H, -1, W).permute(0, 2, 1, 3)
        )  # (B,C,H,W)

        return self.gamma * (out_H + out_W) + modal1


class BiModalRCCAModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        inter_channels = in_channels // 4
        self.conva1 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False)
        self.conva2 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False)

        self.cca = CrossModalCCA(inter_channels)

        self.bottleneck = nn.Conv2d(
            in_channels + inter_channels, in_channels, kernel_size=1, bias=False
        )

    def forward(self, modal1, modal2, recurrence=2):
        x1 = self.conva1(modal1)
        x2 = self.conva2(modal2)
        out = x1
        for _ in range(recurrence):
            out = self.cca(out, x2)
        out = self.bottleneck(torch.cat([modal1, out], dim=1))

        return out
