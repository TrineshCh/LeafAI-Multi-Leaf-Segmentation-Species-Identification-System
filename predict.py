"""
End-to-end prediction pipeline:
1. Segment overlapping leaves using DeepLabv3
2. Separate individual leaf instances
3. Classify each leaf using SVM
"""
import os
import sys
import numpy as np
import cv2
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

import config
from model_deeplabv3 import load_segmentation_model
from feature_extractor import DeepFeatureExtractor, extract_handcrafted_features
from classifier_svm import LeafSVMClassifier
from utils import (
    get_device, segment_individual_leaves, extract_leaf_roi,
    visualize_leaf_instances
)


class LeafPipeline:
    """Complete pipeline for leaf segmentation and classification."""

    def __init__(self, seg_model_path=None, svm_model_path=None, device=None):
        self.device = device or get_device()
        print(f"Using device: {self.device}")

        # Load segmentation model
        print("Loading DeepLabv3 segmentation model...")
        self.seg_model = load_segmentation_model(seg_model_path, self.device)

        # Load SVM classifier
        print("Loading SVM classifier...")
        self.classifier = LeafSVMClassifier()
        self.classifier.load(svm_model_path)

        # Feature extractor
        self.feature_extractor = DeepFeatureExtractor(self.device)

        # Preprocessing transforms
        self.seg_transform = A.Compose([
            A.Resize(config.INPUT_SIZE[0], config.INPUT_SIZE[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        self.clf_transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        # Load class names from SVM or config
        self.class_names = config.LEAF_CLASSES

    @torch.no_grad()
    def segment(self, image_bgr):
        """
        Run segmentation on an input image.

        Args:
            image_bgr: Input image in BGR format (numpy array).

        Returns:
            Binary mask (H, W) with values 0/1.
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        # Preprocess
        augmented = self.seg_transform(image=image_rgb)
        input_tensor = augmented["image"].unsqueeze(0).to(self.device)

        # Predict
        output = self.seg_model(input_tensor)
        logits = output["out"]
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

        # Resize back to original size
        pred_resized = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        return pred_resized

    def classify_leaf(self, leaf_roi_bgr, unknown_threshold=0.6):
        """
        Classify a single segmented leaf.

        Args:
            leaf_roi_bgr: Cropped leaf image in BGR format.
            unknown_threshold: Minimum confidence to accept classification.
                If max probability is below this, classify as "Unknown".

        Returns:
            Predicted class name, confidence score.
        """
        # Prepare for deep feature extraction
        leaf_rgb = cv2.cvtColor(leaf_roi_bgr, cv2.COLOR_BGR2RGB)
        augmented = self.clf_transform(image=leaf_rgb)
        input_tensor = augmented["image"].unsqueeze(0)

        # Extract features
        deep_feat = self.feature_extractor.extract(input_tensor).flatten()
        hc_feat = extract_handcrafted_features(leaf_roi_bgr)
        combined = np.concatenate([deep_feat, hc_feat]).reshape(1, -1)

        # Predict
        pred_label = self.classifier.predict(combined)[0]
        probas = self.classifier.predict_proba(combined)[0]
        confidence = probas[pred_label]

        # Reject low-confidence predictions as Unknown
        if confidence < unknown_threshold:
            return "Unknown", confidence

        class_name = self.class_names[pred_label] if pred_label < len(self.class_names) else f"Class_{pred_label}"

        return class_name, confidence

    def process_image(self, image_path, save_dir=None):
        """
        Full pipeline: segment, separate, classify.

        Args:
            image_path: Path to input image.
            save_dir: Directory to save results (optional).

        Returns:
            List of (class_name, confidence, bbox) for each detected leaf.
        """
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        print(f"\nProcessing: {image_path}")
        print(f"Image size: {image_bgr.shape[1]}x{image_bgr.shape[0]}")

        # Step 1: Segment leaves
        print("  Step 1: Segmenting leaves...")
        mask = self.segment(image_bgr)
        print(f"  Leaf pixels: {mask.sum()} / {mask.size} ({100 * mask.sum() / mask.size:.1f}%)")

        # Step 2: Separate individual leaves
        print("  Step 2: Separating individual leaves...")
        leaf_masks, bboxes = segment_individual_leaves(mask)
        print(f"  Found {len(leaf_masks)} individual leaves")

        # Step 3: Classify each leaf
        print("  Step 3: Classifying each leaf...")
        results = []
        class_labels = []

        for i, (lmask, bbox) in enumerate(zip(leaf_masks, bboxes)):
            roi = extract_leaf_roi(image_bgr, lmask, bbox)
            if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
                continue
            class_name, confidence = self.classify_leaf(roi)
            results.append({
                "leaf_id": i + 1,
                "class": class_name,
                "confidence": float(confidence),
                "bbox": bbox,
            })
            class_labels.append(f"{class_name} ({confidence:.2f})")
            print(f"    Leaf {i + 1}: {class_name} (confidence: {confidence:.3f})")

        # Save visualizations
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(image_path))[0]

            # Save segmentation mask
            mask_vis = (mask * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(save_dir, f"{base_name}_mask.png"), mask_vis)

            # Save annotated image
            visualize_leaf_instances(
                image_bgr, leaf_masks, bboxes, class_labels,
                save_path=os.path.join(save_dir, f"{base_name}_result.png")
            )

        return results


def main():
    """Run prediction on a single image or directory."""
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path_or_dir> [output_dir]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else config.OUTPUT_DIR

    pipeline = LeafPipeline()

    if os.path.isfile(input_path):
        results = pipeline.process_image(input_path, save_dir=output_dir)
        print(f"\nResults: {len(results)} leaves detected and classified.")
        for r in results:
            print(f"  Leaf {r['leaf_id']}: {r['class']} ({r['confidence']:.3f})")

    elif os.path.isdir(input_path):
        image_files = [
            f for f in os.listdir(input_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
        ]
        print(f"Processing {len(image_files)} images...")

        for img_file in image_files:
            img_path = os.path.join(input_path, img_file)
            try:
                results = pipeline.process_image(img_path, save_dir=output_dir)
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
    else:
        print(f"Path not found: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
