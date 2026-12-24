
import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18(num_classes=10):
    model = resnet18(weights=None)

    # Adapt first convolution for CIFAR-10 images
    model.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    # Remove initial max pooling
    model.maxpool = nn.Identity()

    # Replace final classification layer
    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model
