"""
Training script for SVM leaf classifier.
Extracts features from segmented leaf images and trains an SVM.
"""
import os
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import LeafClassificationDataset, get_clf_transform
from feature_extractor import DeepFeatureExtractor, extract_handcrafted_features
from classifier_svm import LeafSVMClassifier
from utils import get_device


def extract_features_from_dataset(dataset, deep_extractor, device, batch_size=16):
    """
    Extract combined (deep + handcrafted) features from a classification dataset.

    Returns:
        X: Feature matrix (N, D).
        y: Labels (N,).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    all_features = []
    all_labels = []

    for images, labels, paths in tqdm(loader, desc="Extracting features"):
        # Deep features
        images_tensor = images.to(device)
        deep_features = deep_extractor.extract(images_tensor)

        # Handcrafted features for each image
        for i, path in enumerate(paths):
            img_bgr = cv2.imread(path)
            if img_bgr is None:
                # Fallback: use zeros
                hc_feat = np.zeros(19, dtype=np.float32)
            else:
                hc_feat = extract_handcrafted_features(img_bgr)

            combined = np.concatenate([deep_features[i], hc_feat])
            all_features.append(combined)

        all_labels.extend(labels.numpy())

    X = np.array(all_features, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)

    return X, y


def train_classifier():
    """Main training pipeline for the SVM classifier."""
    device = get_device()
    print(f"Using device: {device}")

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.FEATURE_DIR, exist_ok=True)

    # Check if classification data exists
    if not os.path.isdir(config.CLASS_DIR):
        print(f"Classification data directory not found: {config.CLASS_DIR}")
        print("Expected structure:")
        print("  data/classes/")
        print("    Tulsi/")
        print("      img1.png")
        print("    Neem/")
        print("      img2.png")
        print("    ...")
        return

    # Dataset
    train_transform = get_clf_transform(train=False)  # No aug for feature extraction
    dataset = LeafClassificationDataset(config.CLASS_DIR, transform=train_transform)

    if len(dataset) == 0:
        print("No images found in classification dataset.")
        return

    class_names = dataset.classes
    print(f"Found {len(dataset)} images across {len(class_names)} classes: {class_names}")

    # Feature extraction
    deep_extractor = DeepFeatureExtractor(device=device)
    print("\nExtracting features...")
    X, y = extract_features_from_dataset(dataset, deep_extractor, device)
    print(f"Feature matrix shape: {X.shape}")

    # Save features for reuse
    np.save(os.path.join(config.FEATURE_DIR, "X_features.npy"), X)
    np.save(os.path.join(config.FEATURE_DIR, "y_labels.npy"), y)
    print("Features saved to disk.")

    # Train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Train SVM
    print("\nTraining SVM classifier...")
    classifier = LeafSVMClassifier()
    classifier.train(X_train, y_train, grid_search=True)

    # Evaluate
    print("\nEvaluating on test set...")
    accuracy, predictions = classifier.evaluate(X_test, y_test, class_names=class_names)

    # Save model
    classifier.save()

    # Plot confusion matrix
    _plot_confusion_matrix(y_test, predictions, class_names)

    return classifier


def _plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot and save confusion matrix."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("Leaf Classification - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {config.OUTPUT_DIR}/confusion_matrix.png")


if __name__ == "__main__":
    train_classifier()
