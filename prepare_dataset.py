"""
Dataset preparation utility.
Generates synthetic training data for testing the pipeline,
and provides helpers to organize real datasets.
"""
import os
import sys
import numpy as np
import cv2
from tqdm import tqdm

import config


def generate_synthetic_data(num_train=100, num_val=20, num_test=20):
    """
    Generate synthetic leaf-like images and masks for testing the pipeline.
    Creates elliptical shapes simulating overlapping leaves.
    """
    print("Generating synthetic dataset for pipeline testing...")

    splits = [
        ("train", config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR, num_train),
        ("val", config.VAL_IMG_DIR, config.VAL_MASK_DIR, num_val),
        ("test", config.TEST_IMG_DIR, config.TEST_MASK_DIR, num_test),
    ]

    for split_name, img_dir, mask_dir, count in splits:
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        for i in tqdm(range(count), desc=f"Generating {split_name}"):
            img, mask = _create_synthetic_leaf_image()
            cv2.imwrite(os.path.join(img_dir, f"{split_name}_{i:04d}.png"), img)
            cv2.imwrite(os.path.join(mask_dir, f"{split_name}_{i:04d}.png"), mask)

    print(f"Generated {num_train} train, {num_val} val, {num_test} test images.")

    # Generate classification data
    _generate_classification_data()


def _create_synthetic_leaf_image(size=512):
    """Create a synthetic image with overlapping leaf-like shapes."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)

    # Random green-ish background
    bg_color = (
        np.random.randint(20, 60),
        np.random.randint(80, 140),
        np.random.randint(20, 60),
    )
    img[:] = bg_color

    # Add 2-5 overlapping leaves
    num_leaves = np.random.randint(2, 6)
    for _ in range(num_leaves):
        # Random ellipse parameters
        cx = np.random.randint(100, size - 100)
        cy = np.random.randint(100, size - 100)
        a = np.random.randint(40, 120)  # semi-major
        b = np.random.randint(20, 60)   # semi-minor
        angle = np.random.randint(0, 180)

        # Leaf color (various greens)
        leaf_color = (
            np.random.randint(10, 80),
            np.random.randint(100, 220),
            np.random.randint(10, 80),
        )

        # Draw leaf on image
        cv2.ellipse(img, (cx, cy), (a, b), angle, 0, 360, leaf_color, -1)

        # Add vein lines
        for v in range(-2, 3):
            vx = int(cx + v * b // 3 * np.cos(np.radians(angle + 90)))
            vy = int(cy + v * b // 3 * np.sin(np.radians(angle + 90)))
            end_x = int(vx + a * np.cos(np.radians(angle)))
            end_y = int(vy + a * np.sin(np.radians(angle)))
            vein_color = tuple(max(0, c - 30) for c in leaf_color)
            cv2.line(img, (vx, vy), (end_x, end_y), vein_color, 1)

        # Draw leaf on mask
        cv2.ellipse(mask, (cx, cy), (a, b), angle, 0, 360, 255, -1)

    # Add some noise
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img, mask


def _generate_classification_data(num_per_class=30):
    """Generate synthetic classification data (individual leaf crops per class)."""
    os.makedirs(config.CLASS_DIR, exist_ok=True)

    # Use a subset of classes for synthetic data
    classes = config.LEAF_CLASSES[:5]

    # Each class gets different color/shape parameters
    class_params = {
        "Tulsi": {"color_range": ((20, 120, 20), (60, 180, 60)), "aspect": (0.6, 0.8)},
        "Neem": {"color_range": ((10, 100, 10), (50, 160, 50)), "aspect": (0.3, 0.5)},
        "Mint": {"color_range": ((30, 140, 30), (80, 200, 80)), "aspect": (0.7, 0.9)},
        "Aloe_Vera": {"color_range": ((20, 100, 20), (70, 170, 70)), "aspect": (0.2, 0.4)},
        "Curry_Leaf": {"color_range": ((5, 80, 5), (40, 140, 40)), "aspect": (0.3, 0.6)},
    }

    for cls in classes:
        cls_dir = os.path.join(config.CLASS_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)

        params = class_params.get(cls, {"color_range": ((20, 100, 20), (60, 180, 60)), "aspect": (0.5, 0.7)})

        for i in range(num_per_class):
            img = _create_single_leaf(params)
            cv2.imwrite(os.path.join(cls_dir, f"{cls}_{i:03d}.png"), img)

    print(f"Generated classification data: {len(classes)} classes x {num_per_class} images each")


def _create_single_leaf(params, size=224):
    """Create a single leaf image for classification."""
    img = np.zeros((size, size, 3), dtype=np.uint8)

    cx, cy = size // 2, size // 2
    a = np.random.randint(60, 90)
    aspect_min, aspect_max = params["aspect"]
    b = int(a * np.random.uniform(aspect_min, aspect_max))
    angle = np.random.randint(0, 180)

    color_min, color_max = params["color_range"]
    leaf_color = tuple(
        np.random.randint(lo, hi) for lo, hi in zip(color_min, color_max)
    )

    cv2.ellipse(img, (cx, cy), (a, b), angle, 0, 360, leaf_color, -1)

    # Add veins
    for v in range(-3, 4):
        vx = int(cx + v * b // 4 * np.cos(np.radians(angle + 90)))
        vy = int(cy + v * b // 4 * np.sin(np.radians(angle + 90)))
        end_x = int(vx + a * 0.9 * np.cos(np.radians(angle)))
        end_y = int(vy + a * 0.9 * np.sin(np.radians(angle)))
        vein_color = tuple(max(0, c - 25) for c in leaf_color)
        cv2.line(img, (vx, vy), (end_x, end_y), vein_color, 1)

    # Texture noise
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def organize_real_dataset(source_dir, split_ratio=(0.7, 0.15, 0.15)):
    """
    Organize a real dataset into train/val/test splits.

    Expected source structure:
        source_dir/
            images/
                img1.jpg
                img2.jpg
            masks/
                img1.png
                img2.png

    Args:
        source_dir: Root directory of the source dataset.
        split_ratio: (train, val, test) ratios.
    """
    src_img_dir = os.path.join(source_dir, "images")
    src_mask_dir = os.path.join(source_dir, "masks")

    if not os.path.isdir(src_img_dir):
        print(f"Source image directory not found: {src_img_dir}")
        return

    images = sorted([f for f in os.listdir(src_img_dir)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

    np.random.seed(42)
    np.random.shuffle(images)

    n = len(images)
    n_train = int(n * split_ratio[0])
    n_val = int(n * split_ratio[1])

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split, files in splits.items():
        img_dst = os.path.join(config.DATA_DIR, split, "images")
        mask_dst = os.path.join(config.DATA_DIR, split, "masks")
        os.makedirs(img_dst, exist_ok=True)
        os.makedirs(mask_dst, exist_ok=True)

        for f in tqdm(files, desc=f"Copying {split}"):
            import shutil
            shutil.copy2(os.path.join(src_img_dir, f), os.path.join(img_dst, f))
            mask_name = os.path.splitext(f)[0] + ".png"
            mask_src = os.path.join(src_mask_dir, mask_name)
            if os.path.exists(mask_src):
                shutil.copy2(mask_src, os.path.join(mask_dst, mask_name))

    print(f"Dataset organized: {n_train} train, {n_val} val, {n - n_train - n_val} test")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "organize":
        if len(sys.argv) < 3:
            print("Usage: python prepare_dataset.py organize <source_dir>")
        else:
            organize_real_dataset(sys.argv[2])
    else:
        generate_synthetic_data()
