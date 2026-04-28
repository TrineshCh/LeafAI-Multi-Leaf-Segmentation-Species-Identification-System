"""
Feature extraction from segmented leaves for SVM classification.
Combines deep CNN features with handcrafted features.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights
from skimage.feature import graycomatrix, graycoprops

import config


class DeepFeatureExtractor:
    """Extract deep features using a pretrained ResNet-50 backbone."""

    def __init__(self, device=None):
        if device is None:
            self.device = torch.device(
                config.DEVICE if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device

        # Load pretrained ResNet-50 and remove the final FC layer
        resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # Remove FC
        self.backbone.to(self.device)
        self.backbone.eval()

    @torch.no_grad()
    def extract(self, image_tensor):
        """
        Extract deep features from a batch of images.

        Args:
            image_tensor: Tensor of shape (B, 3, 224, 224), normalized.

        Returns:
            numpy array of shape (B, 2048).
        """
        image_tensor = image_tensor.to(self.device)
        features = self.backbone(image_tensor)
        features = features.squeeze(-1).squeeze(-1)
        return features.cpu().numpy()


def extract_handcrafted_features(image_bgr):
    """
    Extract handcrafted features from a single leaf image (BGR format).

    Features include:
    - Color histograms (HSV)
    - Shape descriptors (area, perimeter, circularity, aspect ratio, solidity)
    - Texture features (GLCM: contrast, dissimilarity, homogeneity, energy, correlation)

    Returns:
        numpy array of shape (19,).
    """
    features = []

    # --- Color features (HSV mean & std) ---
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    for ch in range(3):
        features.append(np.mean(hsv[:, :, ch]))
        features.append(np.std(hsv[:, :, ch]))
    # 6 features

    # --- Shape features ---
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-6)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / (h + 1e-6)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        extent = area / (w * h + 1e-6)
        equi_diameter = np.sqrt(4 * area / np.pi)

        features.extend([
            area / (image_bgr.shape[0] * image_bgr.shape[1]),  # normalized area
            circularity,
            aspect_ratio,
            solidity,
            extent,
            equi_diameter / max(image_bgr.shape[:2]),  # normalized diameter
        ])
    else:
        features.extend([0.0] * 6)
    # 6 features (total: 12)

    # --- Texture features (GLCM) ---
    gray_resized = cv2.resize(gray, (128, 128))
    # Quantize to fewer gray levels for GLCM
    gray_quantized = (gray_resized // 4).astype(np.uint8)
    glcm = graycomatrix(
        gray_quantized, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2],
        levels=64, symmetric=True, normed=True
    )
    contrast = graycoprops(glcm, 'contrast').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    asm = graycoprops(glcm, 'ASM').mean()
    entropy_val = -np.sum(glcm * np.log2(glcm + 1e-10)) / glcm.size

    features.extend([contrast, dissimilarity, homogeneity, energy, correlation, asm, entropy_val])
    # 7 features (total: 19)

    return np.array(features, dtype=np.float32)


def extract_combined_features(image_bgr, image_tensor, deep_extractor):
    """
    Combine deep CNN features with handcrafted features for a single image.

    Args:
        image_bgr: Original BGR image (numpy array).
        image_tensor: Preprocessed tensor (1, 3, 224, 224).
        deep_extractor: DeepFeatureExtractor instance.

    Returns:
        numpy array of combined features.
    """
    deep_feat = deep_extractor.extract(image_tensor).flatten()
    handcrafted_feat = extract_handcrafted_features(image_bgr)
    return np.concatenate([deep_feat, handcrafted_feat])
