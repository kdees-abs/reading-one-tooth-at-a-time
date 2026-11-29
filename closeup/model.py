"""Heatmap network shared by all three methods: ResNet-18 encoder (ImageNet weights) + light feature-pyramid decoder.

Input  3 x n x n  [image, image, focus]
Output 2 x n x n  logits of the CEJ and apex heatmaps
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class LandmarkNet(nn.Module):
    def __init__(self, pretrained=True, width=128, up=64):
        super().__init__()
        b = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(b.conv1, b.bn1, b.relu)                        # stride 2
        self.pool = b.maxpool
        self.layers = nn.ModuleList([b.layer1, b.layer2, b.layer3, b.layer4])     # strides 4, 8, 16, 32
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        self.stem_lat = nn.Conv2d(64, width, 1)
        self.up = nn.Sequential(nn.Conv2d(width, up, 3, padding=1), nn.BatchNorm2d(up), nn.ReLU(inplace=True),
                                nn.Conv2d(up, up, 3, padding=1), nn.BatchNorm2d(up), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(up, 2, 1)
        with torch.no_grad():
            self.head.bias.fill_(-4.6)  # start near "no landmark here" (p = 0.01)

    def forward(self, x):
        s2 = self.stem(x)
        f, feats = self.pool(s2), []
        for layer in self.layers:
            f = layer(f)
            feats.append(f)
        y = self.lat[3](feats[3])
        for i in (2, 1, 0):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="nearest") + self.lat[i](feats[i])
        y = self.smooth(y)
        y = F.interpolate(y, size=s2.shape[-2:], mode="bilinear", align_corners=False) + self.stem_lat(s2)
        y = self.head(self.up(y))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def focal_loss(logit, gt, alpha=2, beta=4):
    """Penalty-reduced focal loss on Gaussian heatmaps (CenterNet). Positives = the Gaussian peaks."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = ((gt == F.max_pool2d(gt, 3, 1, 1)) & (gt > 0.8)).float()
    pos_l = (torch.log(p) * (1 - p) ** alpha * pos).sum()
    neg_l = (torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * (1 - pos)).sum()
    return -(pos_l + neg_l) / pos.sum().clamp(min=1)


def loss(logits, target):
    return focal_loss(logits[:, 0], target[:, 0]) + focal_loss(logits[:, 1], target[:, 1])
