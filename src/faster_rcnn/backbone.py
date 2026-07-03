from torch import nn


def conv_relu(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class SimpleBackbone(nn.Module):
    """Small teaching backbone kept as a lightweight fallback."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            conv_relu(3, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(128, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(256, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, images):
        return self.features(images)


class VGGStyleBackbone(nn.Module):
    """VGG-style shared convolutional backbone.

    This is not a pretrained VGG16 clone, but it follows the same idea:
    deeper stacked 3x3 conv blocks and a stride-16 feature map for detection.
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            conv_relu(3, 64),
            conv_relu(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(64, 128),
            conv_relu(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(128, 256),
            conv_relu(256, 256),
            conv_relu(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(256, 512),
            conv_relu(512, 512),
            conv_relu(512, 512),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(512, 512),
            conv_relu(512, 512),
            conv_relu(512, 512),
        )

    def forward(self, images):
        return self.features(images)
