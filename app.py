"""
Gradio web application for leaf segmentation and classification.
Provides an interactive UI for uploading images and viewing results.
"""
import os
import numpy as np
import cv2
import torch
import gradio as gr

import config
from predict import LeafPipeline


def create_app():
    """Create and configure the Gradio application."""

    pipeline = None

    def load_pipeline():
        nonlocal pipeline
        if pipeline is None:
            pipeline = LeafPipeline()
        return pipeline

    def process_image(input_image):
        """Process an uploaded image through the full pipeline."""
        if input_image is None:
            return None, "Please upload an image."

        pipe = load_pipeline()

        # Convert from RGB (Gradio) to BGR (OpenCV)
        image_bgr = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)

        # Step 1: Segment
        mask = pipe.segment(image_bgr)

        # Step 2: Separate individual leaves
        from utils import segment_individual_leaves, extract_leaf_roi
        leaf_masks, bboxes = segment_individual_leaves(mask)

        # Step 3: Classify each leaf
        results = []
        vis_image = image_bgr.copy()
        import matplotlib.pyplot as plt
        colors = (plt.cm.tab10(np.linspace(0, 1, max(len(leaf_masks), 10)))[:, :3] * 255).astype(int)

        for i, (lmask, bbox) in enumerate(zip(leaf_masks, bboxes)):
            roi = extract_leaf_roi(image_bgr, lmask, bbox)
            if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
                continue

            class_name, confidence = pipe.classify_leaf(roi)
            results.append(f"Leaf {i + 1}: {class_name} (confidence: {confidence:.3f})")

            # Draw on visualization
            color = tuple(int(c) for c in colors[i % len(colors)])
            x, y, w, h = bbox
            contours, _ = cv2.findContours(lmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_image, contours, -1, color, 2)
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)
            label = f"{class_name} ({confidence:.2f})"
            cv2.putText(vis_image, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Convert back to RGB for display
        vis_rgb = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)

        # Create mask overlay
        mask_overlay = input_image.copy()
        mask_colored = np.zeros_like(mask_overlay)
        mask_colored[mask > 0] = [0, 255, 0]
        mask_overlay = cv2.addWeighted(mask_overlay, 0.7, mask_colored, 0.3, 0)

        result_text = f"Detected {len(results)} leaves:\n" + "\n".join(results)

        return vis_rgb, mask_overlay, result_text

    # Build Gradio interface
    with gr.Blocks(title="Leaf Segmentation & Classification") as demo:
        gr.Markdown("""
        # Leaf Segmentation and Classification
        ### DeepLabv3 + SVM Pipeline for Overlapping Medicinal Leaves

        Upload an image containing medicinal leaves. The system will:
        1. **Segment** leaves from the background using DeepLabv3
        2. **Separate** individual overlapping leaves
        3. **Classify** each leaf species using SVM

        """)

        with gr.Row():
            with gr.Column():
                input_image = gr.Image(label="Upload Leaf Image", type="numpy")
                process_btn = gr.Button("Analyze Leaves", variant="primary")

            with gr.Column():
                output_result = gr.Image(label="Detected & Classified Leaves")
                output_mask = gr.Image(label="Segmentation Mask Overlay")
                output_text = gr.Textbox(label="Classification Results", lines=10)

        process_btn.click(
            fn=process_image,
            inputs=[input_image],
            outputs=[output_result, output_mask, output_text],
        )

        gr.Markdown("""
        ### Supported Leaf Species
        Tulsi, Neem, Mint, Aloe Vera, Curry Leaf, Basil,
        Lemon Balm, Ashwagandha, Amla, Hibiscus
        """)

    return demo


if __name__ == "__main__":
    demo = create_app()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
