"""
Augment the real Mendeley medicinal leaf images to create a robust
multi-class classification and segmentation dataset.

Uses the 100 real leaf images (2 species x 50) and:
1. Creates segmentation masks using GrabCut algorithm
2. Generates augmented training/val/test splits
3. Creates overlapping leaf composite images for segmentation training
"""
import os
import sys
import random
import numpy as np
import cv2
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASS_DIR = os.path.join(BASE_DIR, "data", "classes")
TRAIN_IMG = os.path.join(BASE_DIR, "data", "train", "images")
TRAIN_MASK = os.path.join(BASE_DIR, "data", "train", "masks")
VAL_IMG = os.path.join(BASE_DIR, "data", "val", "images")
VAL_MASK = os.path.join(BASE_DIR, "data", "val", "masks")
TEST_IMG = os.path.join(BASE_DIR, "data", "test", "images")
TEST_MASK = os.path.join(BASE_DIR, "data", "test", "masks")


def create_leaf_mask(image_bgr):
    """
    Create a binary leaf segmentation mask using GrabCut.
    Works well for leaf images with relatively uniform backgrounds.
    """
    h, w = image_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)

    # Initial rectangle - assume leaf is roughly centered
    margin_x = int(w * 0.05)
    margin_y = int(h * 0.05)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(image_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # Fallback: simple thresholding
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        lower_green = np.array([20, 30, 30])
        upper_green = np.array([90, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        return mask_green

    # Convert GrabCut mask to binary
    binary_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Clean up with morphological operations
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    return binary_mask


def create_overlapping_composite(leaf_images, leaf_masks, canvas_size=512):
    """
    Create a composite image with overlapping leaves on a natural background.
    Returns the composite image and its combined mask.
    """
    # Create background (soil/ground color)
    bg_color = (
        random.randint(100, 160),
        random.randint(90, 140),
        random.randint(60, 100),
    )
    canvas = np.full((canvas_size, canvas_size, 3), bg_color, dtype=np.uint8)
    # Add background texture
    noise = np.random.normal(0, 15, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    mask_canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    num_leaves = random.randint(2, min(5, len(leaf_images)))
    indices = random.sample(range(len(leaf_images)), num_leaves)

    for idx in indices:
        leaf = leaf_images[idx].copy()
        lmask = leaf_masks[idx].copy()

        # Random scale
        scale = random.uniform(0.3, 0.8)
        new_h = int(leaf.shape[0] * scale)
        new_w = int(leaf.shape[1] * scale)
        if new_h < 30 or new_w < 30:
            continue

        leaf = cv2.resize(leaf, (new_w, new_h))
        lmask = cv2.resize(lmask, (new_w, new_h))

        # Random rotation
        angle = random.uniform(0, 360)
        M = cv2.getRotationMatrix2D((new_w // 2, new_h // 2), angle, 1.0)
        leaf = cv2.warpAffine(leaf, M, (new_w, new_h))
        lmask = cv2.warpAffine(lmask, M, (new_w, new_h))

        # Random position
        max_x = max(1, canvas_size - new_w)
        max_y = max(1, canvas_size - new_h)
        x = random.randint(0, max_x)
        y = random.randint(0, max_y)

        # Clip to canvas bounds
        paste_h = min(new_h, canvas_size - y)
        paste_w = min(new_w, canvas_size - x)

        # Paste leaf onto canvas using mask
        leaf_roi = leaf[:paste_h, :paste_w]
        mask_roi = lmask[:paste_h, :paste_w]

        mask_bool = mask_roi > 127
        canvas_region = canvas[y:y + paste_h, x:x + paste_w]
        canvas_region[mask_bool] = leaf_roi[mask_bool]
        mask_canvas[y:y + paste_h, x:x + paste_w][mask_bool] = 255

    return canvas, mask_canvas


def augment_image(image, mask=None):
    """Apply random augmentations to a single image."""
    augmented = image.copy()
    aug_mask = mask.copy() if mask is not None else None

    # Random flip
    if random.random() > 0.5:
        augmented = cv2.flip(augmented, 1)
        if aug_mask is not None:
            aug_mask = cv2.flip(aug_mask, 1)

    if random.random() > 0.5:
        augmented = cv2.flip(augmented, 0)
        if aug_mask is not None:
            aug_mask = cv2.flip(aug_mask, 0)

    # Random rotation
    angle = random.uniform(-30, 30)
    h, w = augmented.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    augmented = cv2.warpAffine(augmented, M, (w, h))
    if aug_mask is not None:
        aug_mask = cv2.warpAffine(aug_mask, M, (w, h))

    # Random brightness/contrast
    alpha = random.uniform(0.8, 1.2)  # contrast
    beta = random.randint(-20, 20)    # brightness
    augmented = cv2.convertScaleAbs(augmented, alpha=alpha, beta=beta)

    # Random color jitter
    if random.random() > 0.5:
        hsv = cv2.cvtColor(augmented, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = np.clip(hsv[:, :, 0] + random.randint(-10, 10), 0, 179)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + random.randint(-30, 30), 0, 255)
        augmented = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return augmented, aug_mask


def main():
    print("=" * 60)
    print("Augmenting Real Medicinal Leaf Dataset")
    print("=" * 60)

    # Step 1: Load all real leaf images
    print("\nStep 1: Loading real leaf images...")
    all_images = []
    all_masks = []
    class_images = {}

    for cls in sorted(os.listdir(CLASS_DIR)):
        cls_path = os.path.join(CLASS_DIR, cls)
        if not os.path.isdir(cls_path):
            continue
        imgs = []
        for fname in sorted(os.listdir(cls_path)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img = cv2.imread(os.path.join(cls_path, fname))
            if img is None:
                continue
            imgs.append(img)
        if imgs:
            class_images[cls] = imgs
            print(f"  {cls}: {len(imgs)} images loaded")

    if not class_images:
        print("No images found! Run download_dataset.py first.")
        return

    # Step 2: Create segmentation masks for all images
    print("\nStep 2: Creating segmentation masks with GrabCut...")
    for cls, imgs in class_images.items():
        masks = []
        for img in tqdm(imgs, desc=f"  Masks for {cls}"):
            mask = create_leaf_mask(img)
            masks.append(mask)
            all_images.append(img)
            all_masks.append(mask)
        class_images[cls] = list(zip(imgs, masks))

    # Step 3: Augment classification data (more images per class)
    print("\nStep 3: Augmenting classification data...")
    target_per_class = 100  # Augment to 100 images per class

    for cls, img_mask_pairs in class_images.items():
        cls_dir = os.path.join(CLASS_DIR, cls)
        current_count = len(img_mask_pairs)
        needed = target_per_class - current_count

        if needed <= 0:
            print(f"  {cls}: already has {current_count} images")
            continue

        print(f"  {cls}: augmenting {current_count} -> {target_per_class} images")
        for i in range(needed):
            src_img, src_mask = random.choice(img_mask_pairs)
            aug_img, _ = augment_image(src_img)
            fname = f"{cls}_aug_{i:03d}.jpg"
            cv2.imwrite(os.path.join(cls_dir, fname), aug_img)

    # Step 4: Create overlapping leaf composites for segmentation training
    print("\nStep 4: Creating overlapping leaf composites for segmentation...")

    for split, img_dir, mask_dir, count in [
        ("train", TRAIN_IMG, TRAIN_MASK, 200),
        ("val", VAL_IMG, VAL_MASK, 40),
        ("test", TEST_IMG, TEST_MASK, 40),
    ]:
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        # Clear old synthetic data
        for f in os.listdir(img_dir):
            os.remove(os.path.join(img_dir, f))
        for f in os.listdir(mask_dir):
            os.remove(os.path.join(mask_dir, f))

        print(f"  Generating {count} {split} composites...")
        for i in tqdm(range(count), desc=f"  {split}"):
            composite, mask = create_overlapping_composite(all_images, all_masks)
            cv2.imwrite(os.path.join(img_dir, f"{split}_{i:04d}.png"), composite)
            cv2.imwrite(os.path.join(mask_dir, f"{split}_{i:04d}.png"), mask)

    # Print summary
    print("\n" + "=" * 60)
    print("AUGMENTATION COMPLETE")
    print("=" * 60)

    print("\nClassification data:")
    for cls in sorted(os.listdir(CLASS_DIR)):
        cls_path = os.path.join(CLASS_DIR, cls)
        if os.path.isdir(cls_path):
            count = len([f for f in os.listdir(cls_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  {cls}: {count} images")

    print(f"\nSegmentation data:")
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(BASE_DIR, "data", split, "images")
        count = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
        print(f"  {split}: {count} images")


if __name__ == "__main__":
    main()
