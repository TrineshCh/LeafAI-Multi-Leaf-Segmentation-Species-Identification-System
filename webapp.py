"""
Flask web application for Universal Leaf Segmentation and Classification.
Uses DeepLabv3 + smart segmentation + CLIP zero-shot classification.
Works on ANY leaf species, not just trained ones.
"""
import os
import uuid
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify, send_from_directory

import config
from smart_segmentation import smart_segment
from universal_classifier import UniversalLeafClassifier
from utils import extract_leaf_roi, get_device

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "static", "uploads")
RESULT_DIR = os.path.join(os.path.dirname(__file__), "static", "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Global models
seg_model = None
classifier = None
device = None


def load_models():
    global seg_model, classifier, device
    import torch
    from model_deeplabv3 import load_segmentation_model

    device = get_device()
    print(f"Device: {device}")

    # Load DeepLabv3 segmentation model
    print("Loading DeepLabv3 segmentation model...")
    try:
        seg_model = load_segmentation_model(device=device)
    except Exception as e:
        print(f"Warning: Could not load DeepLabv3: {e}")
        print("Will use color-based segmentation only.")
        seg_model = None

    # Load CLIP universal classifier
    print("Loading CLIP universal classifier...")
    classifier = UniversalLeafClassifier()
    print("All models loaded!")


def numpy_to_base64(img_array, fmt=".png"):
    _, buffer = cv2.imencode(fmt, img_array)
    return base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    uid = str(uuid.uuid4())[:8]
    ext = os.path.splitext(file.filename)[1] or ".png"
    upload_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    file.save(upload_path)

    try:
        image_bgr = cv2.imread(upload_path)
        if image_bgr is None:
            return jsonify({"error": "Could not read image"}), 400

        h, w = image_bgr.shape[:2]

        # Resize if too large (for speed)
        max_dim = 1024
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
            h, w = image_bgr.shape[:2]

        # Step 1 & 2: Smart segmentation + instance separation
        mask, leaf_masks, bboxes = smart_segment(image_bgr, seg_model, device)
        leaf_pixel_pct = round(100 * mask.sum() / mask.size, 1)

        # Step 3: Classify each leaf using CLIP
        results = []
        vis_image = image_bgr.copy()

        colors = [
            (46, 204, 113), (52, 152, 219), (231, 76, 60),
            (241, 196, 15), (155, 89, 182), (230, 126, 34),
            (26, 188, 156), (192, 57, 43), (22, 160, 133),
            (44, 62, 80), (39, 174, 96), (41, 128, 185),
        ]

        leaf_idx = 0
        for i, (lmask, bbox) in enumerate(zip(leaf_masks, bboxes)):
            roi = extract_leaf_roi(image_bgr, lmask, bbox)
            if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
                continue

            # Check if it's actually a leaf — skip non-leaf ROIs
            is_leaf, leaf_prob = classifier.is_leaf(roi)
            if not is_leaf:
                continue

            # Classify with CLIP
            predictions = classifier.classify(roi, top_k=3)
            top_species, top_display, top_conf = predictions[0]

            color = colors[leaf_idx % len(colors)]
            leaf_idx += 1
            x, y, bw, bh = bbox

            # Draw contour
            contours, _ = cv2.findContours(lmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_image, contours, -1, color, 3)
            cv2.rectangle(vis_image, (x, y), (x + bw, y + bh), color, 2)

            # Label
            label = f"{top_display} ({top_conf:.0%})"
            (tw, th_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(y, th_text + 12)
            cv2.rectangle(vis_image, (x, label_y - th_text - 8), (x + tw + 8, label_y + 4), color, -1)
            cv2.putText(vis_image, label, (x + 4, label_y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # Build result
            leaf_result = {
                "id": leaf_idx,
                "species": top_species,
                "display_name": top_display,
                "confidence": round(float(top_conf), 3),
                "is_leaf": is_leaf,
                "leaf_probability": round(float(leaf_prob), 3),
                "bbox": {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)},
                "area_px": int(np.sum(lmask)),
                "top_3": [
                    {"species": s, "name": d, "confidence": round(float(c), 3)}
                    for s, d, c in predictions
                ],
            }
            results.append(leaf_result)

        # Create visualization images
        # Segmentation mask overlay
        mask_overlay = image_bgr.copy()
        green_overlay = np.zeros_like(image_bgr)
        green_overlay[mask > 0] = (0, 200, 0)
        mask_overlay = cv2.addWeighted(mask_overlay, 0.6, green_overlay, 0.4, 0)

        # Heatmap
        mask_vis = (mask * 255).astype(np.uint8)
        mask_colored = cv2.applyColorMap(mask_vis, cv2.COLORMAP_JET)
        heatmap = cv2.addWeighted(image_bgr, 0.5, mask_colored, 0.5, 0)

        # Instance colormap — each leaf gets a different color
        instance_vis = image_bgr.copy()
        for idx, lmask in enumerate(leaf_masks):
            color = colors[idx % len(colors)]
            overlay = np.zeros_like(image_bgr)
            overlay[lmask > 0] = color
            instance_vis = cv2.addWeighted(instance_vis, 1.0, overlay, 0.4, 0)

        # Encode
        original_b64 = numpy_to_base64(image_bgr)
        result_b64 = numpy_to_base64(vis_image)
        mask_b64 = numpy_to_base64(mask_overlay)
        heatmap_b64 = numpy_to_base64(heatmap)
        instance_b64 = numpy_to_base64(instance_vis)

        unique_species = list(set(r["display_name"] for r in results))

        return jsonify({
            "success": True,
            "image_size": {"width": w, "height": h},
            "leaf_coverage": leaf_pixel_pct,
            "num_leaves": len(results),
            "unique_species": unique_species,
            "leaves": results,
            "images": {
                "original": f"data:image/png;base64,{original_b64}",
                "result": f"data:image/png;base64,{result_b64}",
                "mask": f"data:image/png;base64,{mask_b64}",
                "heatmap": f"data:image/png;base64,{heatmap_b64}",
                "instances": f"data:image/png;base64,{instance_b64}",
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(upload_path):
            os.remove(upload_path)


@app.route("/sample/<filename>")
def sample_image(filename):
    test_dir = os.path.join(os.path.dirname(__file__), "data", "test", "images")
    return send_from_directory(test_dir, filename)


@app.route("/api/samples")
def list_samples():
    test_dir = os.path.join(os.path.dirname(__file__), "data", "test", "images")
    samples = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])[:6]
    return jsonify({"samples": samples})


if __name__ == "__main__":
    print("=" * 50)
    print("Loading Universal Leaf Analysis Pipeline")
    print("=" * 50)
    load_models()
    print("\nStarting web server at http://localhost:8080")
    app.run(debug=False, host="0.0.0.0", port=8080)
