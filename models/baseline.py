"""
Simple baseline models
"""

import torch.nn as nn


class SimpleBaseline(nn.Module):
    """Simple CNN baseline"""

    def __init__(self, num_classes=2, in_channels=13, num_layers=3):
        super().__init__()

        layers = []
        in_ch = in_channels
        out_ch = 32

        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            in_ch = out_ch
            out_ch *= 2

        self.features = nn.Sequential(*layers)

        # Global average pooling + classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x
