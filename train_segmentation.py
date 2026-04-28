"""
Training script for DeepLabv3 leaf segmentation model.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import LeafSegmentationDataset, get_seg_train_transform, get_seg_val_transform
from model_deeplabv3 import build_deeplabv3, SegmentationLoss
from utils import get_device, compute_iou, compute_dice


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_iou = 0
    total_dice = 0
    count = 0

    pbar = tqdm(dataloader, desc="Training")
    for images, masks, _ in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        output = model(images)
        logits = output["out"]

        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        # Metrics
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        gt = masks.cpu().numpy()

        batch_iou = np.mean([compute_iou(pred[i], gt[i]) for i in range(len(pred))])
        batch_dice = np.mean([compute_dice(pred[i], gt[i]) for i in range(len(pred))])

        total_loss += loss.item()
        total_iou += batch_iou
        total_dice += batch_dice
        count += 1

        pbar.set_postfix(loss=f"{loss.item():.4f}", iou=f"{batch_iou:.4f}")

    return total_loss / count, total_iou / count, total_dice / count


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    total_iou = 0
    total_dice = 0
    count = 0

    for images, masks, _ in tqdm(dataloader, desc="Validation"):
        images = images.to(device)
        masks = masks.to(device)

        output = model(images)
        logits = output["out"]

        loss = criterion(logits, masks)

        pred = torch.argmax(logits, dim=1).cpu().numpy()
        gt = masks.cpu().numpy()

        batch_iou = np.mean([compute_iou(pred[i], gt[i]) for i in range(len(pred))])
        batch_dice = np.mean([compute_dice(pred[i], gt[i]) for i in range(len(pred))])

        total_loss += loss.item()
        total_iou += batch_iou
        total_dice += batch_dice
        count += 1

    return total_loss / count, total_iou / count, total_dice / count


def train_segmentation():
    """Main training loop for segmentation."""
    device = get_device()
    print(f"Using device: {device}")

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Datasets
    train_dataset = LeafSegmentationDataset(
        config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR,
        transform=get_seg_train_transform()
    )
    val_dataset = LeafSegmentationDataset(
        config.VAL_IMG_DIR, config.VAL_MASK_DIR,
        transform=get_seg_val_transform()
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=config.SEG_BATCH_SIZE,
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.SEG_BATCH_SIZE,
        shuffle=False, num_workers=4, pin_memory=True
    )

    # Model
    model = build_deeplabv3(pretrained=True)
    model.to(device)

    # Loss and optimizer
    criterion = SegmentationLoss(ce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.SEG_LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.SEG_EPOCHS)

    # Training loop
    best_val_iou = 0.0
    history = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": []}

    print(f"\nStarting training for {config.SEG_EPOCHS} epochs...")
    for epoch in range(config.SEG_EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{config.SEG_EPOCHS}]")
        start = time.time()

        train_loss, train_iou, train_dice = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_iou, val_dice = validate(model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - start

        print(f"  Train Loss: {train_loss:.4f} | IoU: {train_iou:.4f} | Dice: {train_dice:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | IoU: {val_iou:.4f} | Dice: {val_dice:.4f}")
        print(f"  Time: {elapsed:.1f}s | LR: {scheduler.get_last_lr()[0]:.6f}")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)

        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_iou": val_iou,
                "val_dice": val_dice,
            }, config.SEG_MODEL_PATH)
            print(f"  >> Saved best model (IoU: {val_iou:.4f})")

    print(f"\nTraining complete. Best Val IoU: {best_val_iou:.4f}")

    # Plot training history
    _plot_history(history)

    return model


def _plot_history(history):
    """Plot and save training curves."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="Train Loss")
    ax1.plot(history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Training & Validation Loss")

    ax2.plot(history["train_iou"], label="Train IoU")
    ax2.plot(history["val_iou"], label="Val IoU")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("IoU")
    ax2.legend()
    ax2.set_title("Training & Validation IoU")

    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "training_history.png"), dpi=150)
    plt.close()
    print(f"Training curves saved to {config.OUTPUT_DIR}/training_history.png")


if __name__ == "__main__":
    train_segmentation()
