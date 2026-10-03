import torch
import torch.nn as nn
from torchvision import models as tv_models

ARCHITECTURES = ["small_cnn", "mobilenet_v3_small", "resnet18", "efficientnet_b0"]

ARCHITECTURE_LABELS = {
    "small_cnn": "CNN tự thiết kế",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "resnet18": "ResNet18",
    "efficientnet_b0": "EfficientNet-B0",
}


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes, in_channels=1, widths=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        layers = []
        previous = in_channels
        for width in widths:
            layers.append(conv_block(previous, width))
            previous = width
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def gray_conv(conv):
    replacement = nn.Conv2d(
        1,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        replacement.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            replacement.bias.copy_(conv.bias)
    return replacement


def build_model(arch, num_classes, pretrained=True):
    if arch == "small_cnn":
        return SmallCNN(num_classes)
    if arch == "mobilenet_v3_small":
        weights = tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.mobilenet_v3_small(weights=weights)
        model.features[0][0] = gray_conv(model.features[0][0])
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if arch == "resnet18":
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.resnet18(weights=weights)
        model.conv1 = gray_conv(model.conv1)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        model.features[0][0] = gray_conv(model.features[0][0])
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Kiến trúc không hỗ trợ: {arch}")


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))
