"""
Configuration for Leaf Segmentation and Classification Pipeline.
"""
import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train", "images")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train", "masks")
VAL_IMG_DIR = os.path.join(DATA_DIR, "val", "images")
VAL_MASK_DIR = os.path.join(DATA_DIR, "val", "masks")
TEST_IMG_DIR = os.path.join(DATA_DIR, "test", "images")
TEST_MASK_DIR = os.path.join(DATA_DIR, "test", "masks")
CLASS_DIR = os.path.join(DATA_DIR, "classes")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FEATURE_DIR = os.path.join(PROJECT_ROOT, "features")

# Segmentation model settings
NUM_SEGMENTATION_CLASSES = 2  # background + leaf
INPUT_SIZE = (512, 512)
SEG_BATCH_SIZE = 4
SEG_LEARNING_RATE = 1e-4
SEG_EPOCHS = 50
SEG_MODEL_PATH = os.path.join(MODEL_DIR, "deeplabv3_leaf_seg.pth")

# SVM classifier settings
SVM_KERNEL = "rbf"
SVM_C = 10.0
SVM_GAMMA = "scale"
SVM_MODEL_PATH = os.path.join(MODEL_DIR, "svm_leaf_classifier.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "feature_scaler.joblib")

# Leaf species classes - auto-detected from data/classes/ directory
LEAF_CLASSES = [
    "Muntingia_calabura",   # Jamaica Cherry
    "Santalum_album",       # Sandalwood
]

NUM_LEAF_CLASSES = len(LEAF_CLASSES)

# Feature extraction settings
FEATURE_BACKBONE = "resnet50"  # backbone used for feature extraction
FEATURE_DIM = 2048 + 19  # CNN features + handcrafted features

# Data augmentation
USE_AUGMENTATION = True

# Device
DEVICE = "cuda"  # will fallback to cpu if cuda unavailable
