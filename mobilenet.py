import torch.nn as nn
from torchvision.models import mobilenet_v2

def MobileNetV2_CIFAR10():

    model = mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        10
    )

    return model