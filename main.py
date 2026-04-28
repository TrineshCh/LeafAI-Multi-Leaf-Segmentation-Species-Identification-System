"""
Main entry point for the Leaf Segmentation and Classification Pipeline.
Orchestrates the full workflow: data prep -> train segmentation -> train classifier -> evaluate.
"""
import os
import sys
import argparse

import config


def main():
    parser = argparse.ArgumentParser(
        description="Leaf Segmentation & Classification Pipeline (DeepLabv3 + SVM)"
    )
    parser.add_argument(
        "command",
        choices=[
            "prepare", "train-seg", "train-clf", "train-all",
            "predict", "evaluate", "app"
        ],
        help="Command to run."
    )
    parser.add_argument("--image", type=str, help="Image path for prediction.")
    parser.add_argument("--output", type=str, default=config.OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")

    args = parser.parse_args()

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    if args.command == "prepare":
        print("=" * 60)
        print("STEP: Preparing Dataset")
        print("=" * 60)
        from prepare_dataset import generate_synthetic_data
        generate_synthetic_data()

    elif args.command == "train-seg":
        print("=" * 60)
        print("STEP: Training DeepLabv3 Segmentation Model")
        print("=" * 60)
        if args.epochs:
            config.SEG_EPOCHS = args.epochs
        from train_segmentation import train_segmentation
        train_segmentation()

    elif args.command == "train-clf":
        print("=" * 60)
        print("STEP: Training SVM Classifier")
        print("=" * 60)
        from train_classifier import train_classifier
        train_classifier()

    elif args.command == "train-all":
        print("=" * 60)
        print("FULL TRAINING PIPELINE")
        print("=" * 60)

        # Step 1: Check data
        if not os.listdir(config.TRAIN_IMG_DIR) if os.path.isdir(config.TRAIN_IMG_DIR) else True:
            print("\nNo training data found. Generating synthetic data first...")
            from prepare_dataset import generate_synthetic_data
            generate_synthetic_data()

        # Step 2: Train segmentation
        print("\n" + "=" * 60)
        print("STEP 1/2: Training DeepLabv3 Segmentation Model")
        print("=" * 60)
        if args.epochs:
            config.SEG_EPOCHS = args.epochs
        from train_segmentation import train_segmentation
        train_segmentation()

        # Step 3: Train classifier
        print("\n" + "=" * 60)
        print("STEP 2/2: Training SVM Classifier")
        print("=" * 60)
        from train_classifier import train_classifier
        train_classifier()

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Segmentation model: {config.SEG_MODEL_PATH}")
        print(f"SVM classifier:     {config.SVM_MODEL_PATH}")

    elif args.command == "predict":
        if not args.image:
            print("Usage: python main.py predict --image <path>")
            sys.exit(1)
        from predict import LeafPipeline
        pipeline = LeafPipeline()
        results = pipeline.process_image(args.image, save_dir=args.output)
        print(f"\nResults saved to {args.output}")

    elif args.command == "evaluate":
        from evaluate import evaluate_segmentation, evaluate_classification
        print("=" * 60)
        print("SEGMENTATION EVALUATION")
        print("=" * 60)
        evaluate_segmentation()
        print("\n" + "=" * 60)
        print("CLASSIFICATION EVALUATION")
        print("=" * 60)
        evaluate_classification()

    elif args.command == "app":
        from app import create_app
        demo = create_app()
        demo.launch(share=False, server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
