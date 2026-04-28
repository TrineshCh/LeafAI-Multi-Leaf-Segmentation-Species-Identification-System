"""
Utility functions for leaf segmentation and classification.
"""
import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from skimage import measure

import config


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def segment_individual_leaves(mask, min_area=500):
    """
    Separate overlapping leaves from a binary segmentation mask
    into individual leaf instances using connected component analysis
    and watershed segmentation.

    Args:
        mask: Binary mask (H, W) with values 0 or 1.
        min_area: Minimum contour area to consider as a leaf.

    Returns:
        List of individual leaf masks (each is H, W binary mask).
        List of bounding boxes (x, y, w, h) for each leaf.
    """
    mask_uint8 = (mask * 255).astype(np.uint8)

    # Distance transform for watershed
    dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    dist_normalized = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Threshold to find sure foreground (peaks)
    _, sure_fg = cv2.threshold(dist_normalized, 0.5 * dist_normalized.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    # Sure background via dilation
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(mask_uint8, kernel, iterations=3)

    # Unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Label markers
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Watershed
    mask_color = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(mask_color, markers)

    # Extract individual leaves
    leaf_masks = []
    bboxes = []
    unique_labels = np.unique(markers)

    for label in unique_labels:
        if label <= 1:  # Skip background and boundary
            continue
        leaf_mask = (markers == label).astype(np.uint8)
        area = np.sum(leaf_mask)
        if area < min_area:
            continue

        # Get bounding box
        contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            leaf_masks.append(leaf_mask)
            bboxes.append((x, y, w, h))

    return leaf_masks, bboxes


def extract_leaf_roi(image, leaf_mask, bbox, padding=10):
    """
    Extract a single leaf region from the image using its mask and bbox.

    Args:
        image: Full image (H, W, 3).
        leaf_mask: Binary mask for this leaf (H, W).
        bbox: Bounding box (x, y, w, h).
        padding: Extra pixels around the bounding box.

    Returns:
        Cropped leaf image with background removed (black).
    """
    x, y, w, h = bbox
    H, W = image.shape[:2]

    # Add padding
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(W, x + w + padding)
    y2 = min(H, y + h + padding)

    # Crop
    roi = image[y1:y2, x1:x2].copy()
    mask_roi = leaf_mask[y1:y2, x1:x2]

    # Apply mask to remove background
    roi[mask_roi == 0] = 0

    return roi


def visualize_segmentation(image, mask, pred_mask=None, save_path=None):
    """Visualize original image, ground truth, and predicted segmentation."""
    n_cols = 3 if pred_mask is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    if pred_mask is not None:
        axes[2].imshow(pred_mask, cmap="gray")
        axes[2].set_title("Predicted Mask")
        axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def visualize_leaf_instances(image, leaf_masks, bboxes, class_names=None, save_path=None):
    """Visualize individually segmented and classified leaves."""
    vis = image.copy()
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(leaf_masks), 10)))[:, :3] * 255

    for i, (lmask, bbox) in enumerate(zip(leaf_masks, bboxes)):
        color = tuple(int(c) for c in colors[i % len(colors)])
        x, y, w, h = bbox

        # Draw contour
        contours, _ = cv2.findContours(lmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

        # Draw bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

        # Label
        label = class_names[i] if class_names and i < len(class_names) else f"Leaf {i + 1}"
        cv2.putText(vis, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title("Detected Leaves")
    plt.axis("off")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def compute_iou(pred, target):
    """Compute Intersection over Union."""
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return 1.0
    return intersection / union


def compute_dice(pred, target):
    """Compute Dice coefficient."""
    intersection = np.logical_and(pred, target).sum()
    total = pred.sum() + target.sum()
    if total == 0:
        return 1.0
    return 2 * intersection / total
