import torch
import torch.nn as nn
import torch.nn.functional as F


class GhostModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, ratio=2, dw_size=3, stride=1):
        super().__init__()
        init_channels = out_channels // ratio
        new_channels = out_channels - init_channels

        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
        )

        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        y = self.primary_conv(x)
        z = self.cheap_operation(y)
        return torch.cat([y, z], dim=1)


class AttentionBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = x * self.channel_attention(x)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = self.spatial_attention(torch.cat([avg_out, max_out], dim=1))
        return x * spatial


class GhostBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.ghost = GhostModule(in_channels, out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, stride, 1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if stride > 1 else nn.Identity()

        self.attention = AttentionBlock(out_channels)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.ghost(x)
        out = self.downsample(out)
        out = self.attention(out)
        return F.relu(out + self.shortcut(x), inplace=True)


class MultiScaleFusion(nn.Module):
    def __init__(self, channels_list, out_channels):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in channels_list])
        self.weights = nn.Parameter(torch.ones(len(channels_list)))

    def forward(self, features):
        target_size = features[0].shape[-2:]
        weights = torch.softmax(self.weights, dim=0)

        fused = 0
        for weight, feature, projection in zip(weights, features, self.projections):
            feature = projection(feature)
            feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            fused = fused + weight * feature
        return fused


class GhostNetV2AgriNet(nn.Module):
    def __init__(self, num_classes=423):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = GhostBlock(32, 64, stride=1)
        self.stage2 = GhostBlock(64, 128, stride=2)
        self.stage3 = GhostBlock(128, 256, stride=2)
        self.stage4 = GhostBlock(256, 512, stride=2)

        self.fusion = MultiScaleFusion([64, 128, 256, 512], 256)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        fused = self.fusion([f1, f2, f3, f4])
        return self.classifier(fused)


def build_model(num_classes=423):
    return GhostNetV2AgriNet(num_classes=num_classes)
