"""
Evaluation script for both segmentation and classification models.
Generates comprehensive metrics and visualizations.
"""
import os
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_recall_fscore_support, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

import config
from dataset import LeafSegmentationDataset, get_seg_val_transform
from model_deeplabv3 import load_segmentation_model
from utils import get_device, compute_iou, compute_dice


def evaluate_segmentation(model_path=None):
    """Evaluate the segmentation model on the test set."""
    device = get_device()
    model = load_segmentation_model(model_path, device)

    test_dataset = LeafSegmentationDataset(
        config.TEST_IMG_DIR, config.TEST_MASK_DIR,
        transform=get_seg_val_transform()
    )

    if len(test_dataset) == 0:
        print("No test images found. Trying validation set...")
        test_dataset = LeafSegmentationDataset(
            config.VAL_IMG_DIR, config.VAL_MASK_DIR,
            transform=get_seg_val_transform()
        )

    if len(test_dataset) == 0:
        print("No images found for evaluation.")
        return

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    ious = []
    dices = []
    pixel_accs = []

    print(f"Evaluating segmentation on {len(test_dataset)} images...")

    with torch.no_grad():
        for images, masks, names in tqdm(test_loader):
            images = images.to(device)
            output = model(images)
            pred = torch.argmax(output["out"], dim=1).squeeze(0).cpu().numpy()
            gt = masks.squeeze(0).numpy()

            iou = compute_iou(pred, gt)
            dice = compute_dice(pred, gt)
            pixel_acc = np.mean(pred == gt)

            ious.append(iou)
            dices.append(dice)
            pixel_accs.append(pixel_acc)

    print("\n--- Segmentation Evaluation Results ---")
    print(f"Mean IoU:        {np.mean(ious):.4f} (+/- {np.std(ious):.4f})")
    print(f"Mean Dice:       {np.mean(dices):.4f} (+/- {np.std(dices):.4f})")
    print(f"Mean Pixel Acc:  {np.mean(pixel_accs):.4f} (+/- {np.std(pixel_accs):.4f})")

    # Save metrics plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(ious, bins=20, color="steelblue", edgecolor="black")
    axes[0].set_title(f"IoU Distribution (mean: {np.mean(ious):.3f})")
    axes[0].set_xlabel("IoU")

    axes[1].hist(dices, bins=20, color="coral", edgecolor="black")
    axes[1].set_title(f"Dice Distribution (mean: {np.mean(dices):.3f})")
    axes[1].set_xlabel("Dice Score")

    axes[2].hist(pixel_accs, bins=20, color="mediumseagreen", edgecolor="black")
    axes[2].set_title(f"Pixel Accuracy (mean: {np.mean(pixel_accs):.3f})")
    axes[2].set_xlabel("Accuracy")

    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "segmentation_evaluation.png"), dpi=150)
    plt.close()
    print(f"Plots saved to {config.OUTPUT_DIR}/segmentation_evaluation.png")

    return {"iou": np.mean(ious), "dice": np.mean(dices), "pixel_acc": np.mean(pixel_accs)}


def evaluate_classification():
    """Evaluate the SVM classifier using saved features."""
    feature_path = os.path.join(config.FEATURE_DIR, "X_features.npy")
    label_path = os.path.join(config.FEATURE_DIR, "y_labels.npy")

    if not os.path.exists(feature_path):
        print("No saved features found. Run train_classifier.py first.")
        return

    X = np.load(feature_path)
    y = np.load(label_path)

    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    from classifier_svm import LeafSVMClassifier
    classifier = LeafSVMClassifier()
    classifier.load()

    # Get class names
    class_dir = config.CLASS_DIR
    class_names = sorted([
        d for d in os.listdir(class_dir)
        if os.path.isdir(os.path.join(class_dir, d))
    ]) if os.path.isdir(class_dir) else config.LEAF_CLASSES

    # Evaluate
    accuracy, predictions = classifier.evaluate(X_test, y_test, class_names=class_names)

    # Detailed metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, average=None
    )

    # Per-class metrics table
    print("\n--- Per-Class Metrics ---")
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 60)
    for i, name in enumerate(class_names):
        if i < len(precision):
            print(f"{name:<20} {precision[i]:>10.4f} {recall[i]:>10.4f} {f1[i]:>10.4f} {support[i]:>10}")

    # Plot confusion matrix
    cm = confusion_matrix(y_test, predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title(f"Confusion Matrix (Accuracy: {accuracy:.3f})")
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "eval_confusion_matrix.png"), dpi=150)
    plt.close()

    # ROC curves (if binary or multiclass)
    if len(class_names) > 2:
        probas = classifier.predict_proba(X_test)
        y_bin = label_binarize(y_test, classes=range(len(class_names)))

        fig, ax = plt.subplots(figsize=(10, 8))
        for i, name in enumerate(class_names):
            if i < y_bin.shape[1]:
                fpr, tpr, _ = roc_curve(y_bin[:, i], probas[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves - Leaf Classification")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(config.OUTPUT_DIR, "roc_curves.png"), dpi=150)
        plt.close()
        print(f"ROC curves saved to {config.OUTPUT_DIR}/roc_curves.png")

    return {"accuracy": accuracy}


if __name__ == "__main__":
    import sys
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    if len(sys.argv) > 1 and sys.argv[1] == "classification":
        evaluate_classification()
    elif len(sys.argv) > 1 and sys.argv[1] == "segmentation":
        evaluate_segmentation()
    else:
        print("Evaluating both models...\n")
        print("=" * 50)
        print("SEGMENTATION EVALUATION")
        print("=" * 50)
        seg_results = evaluate_segmentation()

        print("\n" + "=" * 50)
        print("CLASSIFICATION EVALUATION")
        print("=" * 50)
        clf_results = evaluate_classification()
