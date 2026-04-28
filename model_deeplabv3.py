"""
DeepLabv3 model for leaf segmentation.
Handles overlapping leaf segmentation using pretrained DeepLabv3 with ResNet backbone.
"""
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

import config


def build_deeplabv3(num_classes=None, pretrained=True):
    """
    Build DeepLabv3 model with ResNet-101 backbone.

    Args:
        num_classes: Number of segmentation classes (default from config).
        pretrained: Whether to use pretrained weights.

    Returns:
        DeepLabv3 model ready for training/inference.
    """
    if num_classes is None:
        num_classes = config.NUM_SEGMENTATION_CLASSES

    if pretrained:
        model = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.DEFAULT)
    else:
        model = deeplabv3_resnet101(weights=None)

    # Replace the classifier head for our number of classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

    return model


def load_segmentation_model(model_path=None, device=None):
    """Load a trained segmentation model from checkpoint."""
    if model_path is None:
        model_path = config.SEG_MODEL_PATH
    if device is None:
        device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    model = build_deeplabv3(pretrained=True)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


class SegmentationLoss(nn.Module):
    """Combined Cross-Entropy + Dice loss for segmentation."""

    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss()

    def dice_loss(self, pred, target, smooth=1.0):
        pred_soft = torch.softmax(pred, dim=1)[:, 1]  # leaf channel
        target_float = target.float()
        intersection = (pred_soft * target_float).sum(dim=(1, 2))
        union = pred_soft.sum(dim=(1, 2)) + target_float.sum(dim=(1, 2))
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice.mean()

    def forward(self, pred, target):
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return self.ce_weight * ce + self.dice_weight * dice
