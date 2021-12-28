from torch import nn
import torchvision
from torchvision import models


def conv(ni, nf, ks=3, stride=1, padding=1, **kwargs):
    """
    Thin wrapper around nn.Conv2d to ensure kaiming initialization. The rest of the api
    remains the same
    """
    _conv = nn.Conv2d(ni, nf, kernel_size=ks, stride=stride,
                      padding=padding, bias=False, **kwargs)
    nn.init.kaiming_normal_(_conv.weight)
    return _conv


def block(ni, nf, **kwargs):
    """
    Block function to play around with convolutions, activations and batchnorms.
    Each part can be changed easily here and then used in the main function get_model()
    Downsampling is done using stride 2
    Args:
        ni: number of input channels to conv layer
        nf: number of output channels to conv layer
    Returns:
        A conv block
    """
    _conv = conv(ni, nf, ks=3, stride=2, padding=1, **kwargs)
    return nn.Sequential(_conv, nn.BatchNorm2d(nf), nn.ReLU())


def get_tiny(num_classes=3):
    """
    Create a tiny model using convolutional blocks, AdaptiveAvgPool and a Linear layer
    """
    return nn.Sequential(
        block(3, 32),
        block(32, 64),
        block(64, 128),
        block(128, 256),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(256, num_classes))


def get_resnet18(num_classes=3):
    """
    Create a Resnet18 pretrained model from torchvision
    """
    model = torchvision.models.resnet18(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model


def get_mobilenet(num_classes=3):
    """
    Create a MobileNetv3 pretrained model from torchvision
    """
    model = torchvision.models.mobilenet_v3_small(pretrained=True)
    num_ftrs = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(num_ftrs, num_classes)
    return model
