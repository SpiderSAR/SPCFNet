import torch

import torch.nn as nn

import torch.nn.functional as F


def channel_shuffle(x, groups):
    batchsize, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x


class shuffleNet_unit(nn.Module):
    def __init__(self, in_channels, out_channels, stride, groups):
        super(shuffleNet_unit, self).__init__()
        mid_channels = out_channels // 4
        self.stride = stride
        self.groups = 1 if in_channels == 64 else groups

        self.GConv1 = nn.Sequential(
            nn.Conv2d(
                in_channels, mid_channels, kernel_size=1, stride=1, groups=self.groups, bias=False
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.DWConv = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=self.groups,
                bias=False,
            ),
            nn.BatchNorm2d(mid_channels),
        )
        self.GConv2 = nn.Sequential(
            nn.Conv2d(
                mid_channels, out_channels, kernel_size=1, stride=1, groups=self.groups, bias=False
            ),
            nn.BatchNorm2d(out_channels),
        )

        if stride == 2:
            self.shortcut = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.GConv1(x)
        out = channel_shuffle(out, self.groups)
        out = self.DWConv(out)
        out = self.GConv2(out)
        if self.stride == 2:
            out = F.relu(torch.cat([out, self.shortcut(x)], dim=1))
        else:
            out = F.relu(out + self.shortcut(x))
        return out


class ShuffleNetFeatures(nn.Module):
    def __init__(self, in_chans=2, groups=4, num_layers=[4, 8, 4], num_channels=[64, 160, 256]):
        super(ShuffleNetFeatures, self).__init__()
        self.groups = groups
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stage2 = self.make_layers(32, num_channels[0], num_layers[0], groups)
        self.stage3 = self.make_layers(num_channels[0], num_channels[1], num_layers[1], groups)
        self.stage4 = self.make_layers(num_channels[1], num_channels[2], num_layers[2], groups)

    def make_layers(self, in_channels, out_channels, num_layers, groups):
        layers = [shuffleNet_unit(in_channels, out_channels - in_channels, 2, groups)]
        in_channels = out_channels
        for _ in range(num_layers - 1):
            layers.append(shuffleNet_unit(in_channels, out_channels, 1, groups))
        return nn.Sequential(*layers)

    def forward(self, x):
        f1 = self.conv1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]
