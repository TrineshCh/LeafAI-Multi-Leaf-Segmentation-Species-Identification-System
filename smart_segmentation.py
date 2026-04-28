"""
Smart leaf segmentation that works on complex real-world images.
Combines DeepLabv3 with colour-based fallback and advanced instance separation.
"""
import numpy as np
import cv2
from scipy.ndimage import maximum_filter, label as scipy_label
from skimage import morphology


# ---------------------------------------------------------------------------
# Mask generation
# ---------------------------------------------------------------------------

def segment_leaves_color(image_bgr):
    """Color-based leaf segmentation using HSV green detection."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, np.array([20, 20, 20]),  np.array([95, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([15, 15, 30]),  np.array([100, 255, 200]))
    mask  = cv2.bitwise_or(mask1, mask2)

    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=2)
    return (mask > 0).astype(np.uint8)


def segment_leaves_adaptive(image_bgr):
    """Adaptive segmentation combining HSV and LAB colour spaces."""
    color_mask = segment_leaves_color(image_bgr)

    lab      = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    a_ch     = lab[:, :, 1]
    _, lab_mask = cv2.threshold(a_ch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lab_mask = (lab_mask > 0).astype(np.uint8)

    combined = cv2.bitwise_or(color_mask, lab_mask)

    k = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k, iterations=3)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k, iterations=1)

    # Extra closing to bridge thin-leaf breaks (e.g. narrow blade leaves)
    k_large  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_large, iterations=1)

    combined = morphology.remove_small_objects(
        combined.astype(bool), min_size=300).astype(np.uint8)
    return combined


# ---------------------------------------------------------------------------
# Peak detection
# ---------------------------------------------------------------------------

def _find_leaf_peaks(mask_uint8, h, w):
    """
    Find one distance-transform peak per physical leaf inside a mask blob.

    Uses scipy maximum_filter (no blurring) so:
      - Vein texture on a single leaf does NOT create extra peaks
        (smooth mask → smooth distance transform → one peak)
      - Two touching leaves DO create two peaks
        (saddle point between them separates the two maxima)

    threshold_rel=0.05 : catches narrow/thin leaves whose distance-transform
    values are naturally lower than a wide leaf's.

    Returns: peak_labels (int32, 0=bg, 1..N=peaks), num_peaks (int)
    """
    erode_px = max(3, int(0.01 * min(h, w)))
    eroded   = cv2.erode(mask_uint8,
                         np.ones((erode_px, erode_px), np.uint8), iterations=1)
    if eroded.sum() == 0:
        eroded = mask_uint8

    dist = cv2.distanceTransform(eroded, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return None, 0

    # Neighbourhood: 6 % of the smaller image dimension.
    # Two leaves whose centres are >6 % apart each produce their own peak.
    min_dist = max(15, int(0.06 * min(h, w)))
    nbhd     = 2 * min_dist + 1

    local_max  = (maximum_filter(dist, size=nbhd) == dist)
    local_max &= (dist >= 0.05 * float(dist.max()))   # ≥5 % of global max
    local_max &= (eroded > 0)

    peak_labels, num_peaks = scipy_label(local_max)
    return peak_labels.astype(np.int32), num_peaks


# ---------------------------------------------------------------------------
# Erosion-based seeding (fallback for heavily-overlapping leaves)
# ---------------------------------------------------------------------------

def _erode_to_seeds(mask_uint8, max_steps=80):
    """
    Progressively erode the mask until the blob splits into multiple
    connected components.  The resulting components become watershed seeds.

    Works for heavily overlapping round leaves where the distance-transform
    approach only finds one peak (combined blob is nearly convex).

    Returns: seed_labels (int32, 0=bg, 1..N), num_seeds (int)
    """
    kernel       = np.ones((3, 3), np.uint8)
    current      = mask_uint8.copy()
    original_sum = int(mask_uint8.sum())

    best_labels = None
    best_count  = 1

    for _ in range(max_steps):
        eroded = cv2.erode(current, kernel, iterations=1)

        # Stop once less than 3 % of the original mask remains
        if eroded.sum() < 0.03 * original_sum or eroded.sum() == 0:
            break

        num_cc, cc_labels = cv2.connectedComponents(eroded)
        # Only count components large enough to be real leaf cores
        min_seed = max(30, int(0.005 * original_sum))
        valid = [lbl for lbl in range(1, num_cc)
                 if int((cc_labels == lbl).sum()) >= min_seed]

        if len(valid) > best_count:
            best_count  = len(valid)
            # Keep only valid components
            cleaned     = np.zeros_like(cc_labels)
            for v in valid:
                cleaned[cc_labels == v] = v
            # Re-label contiguously 1..N
            best_labels, _ = scipy_label(cleaned > 0)

        current = eroded

    if best_count <= 1 or best_labels is None:
        return None, 1

    return best_labels.astype(np.int32), best_count


# ---------------------------------------------------------------------------
# Watershed
# ---------------------------------------------------------------------------

def _watershed_with_seeds(mask_uint8, seed_labels, num_seeds, original_mask, min_area):
    """
    Run marker-controlled watershed.

    seed_labels  : int array  (0=background, 1..N = seed regions)
    num_seeds    : N
    original_mask: binary (0/1) uint8, same shape
    """
    sure_bg = cv2.dilate(mask_uint8, np.ones((3, 3), np.uint8), iterations=3)
    sure_fg = (seed_labels > 0).astype(np.uint8) * 255
    unknown = cv2.subtract(sure_bg, sure_fg)

    # markers: background=1, seeds=2..N+1, unknown=0
    markers = (seed_labels + 1).astype(np.int32)
    markers[unknown == 255] = 0

    mask_color = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)
    markers    = cv2.watershed(mask_color, markers)

    leaf_masks, bboxes = [], []
    for lbl in range(2, num_seeds + 2):
        lmask = (markers == lbl).astype(np.uint8)
        lmask = cv2.dilate(lmask, np.ones((3, 3), np.uint8), iterations=2)
        lmask = cv2.bitwise_and(lmask, original_mask)

        if int(lmask.sum()) < min_area:
            continue

        contours, _ = cv2.findContours(
            lmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)

        # Discard very thin slivers (artefacts)
        if max(bw, bh) / (min(bw, bh) + 1) > 12:
            continue

        leaf_masks.append(lmask)
        bboxes.append((x, y, bw, bh))

    return leaf_masks, bboxes


def _blob_to_leaves(blob_mask, image_bgr, min_area, h, w):
    """
    Given ONE connected-component blob, return the leaf instances inside it.

    Strategy
    --------
    1. Distance-transform local-maxima  — works when leaves only touch.
       Each leaf centre is a distinct peak.
    2. Erosion-based seeding fallback   — works for heavily overlapping leaves.
       Progressively erode until the blob splits into N components.
    Both strategies then use marker-controlled watershed.
    """
    mask_uint8 = (blob_mask * 255).astype(np.uint8)

    # --- Primary: local-maxima peak detection ---
    peak_labels, num_peaks = _find_leaf_peaks(mask_uint8, h, w)

    if num_peaks == 0:
        return [], []

    if num_peaks >= 2:
        lmasks, lbboxes = _watershed_with_seeds(
            mask_uint8, peak_labels, num_peaks, blob_mask, min_area)
        if lmasks:
            return lmasks, lbboxes

    # --- Fallback: erosion seeding for heavily-overlapping blobs ---
    seed_labels, n_seeds = _erode_to_seeds(mask_uint8)

    if n_seeds >= 2:
        lmasks, lbboxes = _watershed_with_seeds(
            mask_uint8, seed_labels, n_seeds, blob_mask, min_area)
        if lmasks:
            return lmasks, lbboxes

    # --- Single leaf — return as-is ---
    contours, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
        return [blob_mask], [(x, y, bw, bh)]
    return [], []


# ---------------------------------------------------------------------------
# Merging helpers
# ---------------------------------------------------------------------------

def _merge_close_components(cc_masks, cc_bboxes, gap_px=20):
    """
    Merge connected-component blobs whose bounding boxes are within gap_px
    pixels of each other.

    This fixes fragmented thin/narrow leaves that appear as multiple separate
    connected components due to colour-segmentation holes.
    Two DIFFERENT leaves that are gap_px apart are also merged here; however,
    they will be correctly RE-SPLIT by _blob_to_leaves via the watershed step.
    """
    if len(cc_masks) <= 1:
        return cc_masks, cc_bboxes

    n      = len(cc_masks)
    merged = [False] * n
    result_masks, result_bboxes = [], []

    for i in range(n):
        if merged[i]:
            continue
        cur = cc_masks[i].copy()
        xi, yi, wi, hi = cc_bboxes[i]

        for j in range(i + 1, n):
            if merged[j]:
                continue
            xj, yj, wj, hj = cc_bboxes[j]

            gap_x = max(0, max(xi, xj) - min(xi + wi, xj + wj))
            gap_y = max(0, max(yi, yj) - min(yi + hi, yj + hj))

            if gap_x <= gap_px and gap_y <= gap_px:
                cur = cv2.bitwise_or(cur, cc_masks[j])
                merged[j] = True

        contours, _ = cv2.findContours(
            (cur * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            result_masks.append(cur)
            result_bboxes.append((x, y, bw, bh))

    return result_masks, result_bboxes


def _merge_overlapping_leaves(leaf_masks, bboxes, overlap_thresh=0.25):
    """
    Merge watershed fragments that still overlap > overlap_thresh of the
    smaller mask, or whose bounding boxes are heavily contained.
    Processes in descending area order so larger leaves absorb smaller ones.
    """
    if len(leaf_masks) <= 1:
        return leaf_masks, bboxes

    n     = len(leaf_masks)
    areas = [int(np.sum(m)) for m in leaf_masks]
    order = sorted(range(n), key=lambda i: -areas[i])
    leaf_masks = [leaf_masks[i] for i in order]
    bboxes     = [bboxes[i]     for i in order]

    merged = [False] * n
    result_masks, result_bboxes = [], []

    for i in range(n):
        if merged[i]:
            continue
        cur = leaf_masks[i].copy()

        for j in range(i + 1, n):
            if merged[j]:
                continue

            intersect    = int(np.sum(cv2.bitwise_and(cur, leaf_masks[j])))
            smaller_area = min(int(np.sum(cur)), int(np.sum(leaf_masks[j])))
            if smaller_area == 0:
                continue
            pixel_overlap = intersect / smaller_area

            xi, yi, wi, hi = bboxes[i]
            xj, yj, wj, hj = bboxes[j]
            ix1, iy1 = max(xi, xj), max(yi, yj)
            ix2, iy2 = min(xi+wi, xj+wj), min(yi+hi, yj+hj)
            bbox_iou = 0.0
            if ix2 > ix1 and iy2 > iy1:
                bbox_iou = (ix2-ix1)*(iy2-iy1) / (min(wi*hi, wj*hj) + 1)

            if pixel_overlap > overlap_thresh or bbox_iou > 0.6:
                cur        = cv2.bitwise_or(cur, leaf_masks[j])
                merged[j]  = True

        contours, _ = cv2.findContours(
            cur, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            result_masks.append(cur)
            result_bboxes.append((x, y, bw, bh))

    return result_masks, result_bboxes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def separate_leaves_advanced(mask, image_bgr, min_area=None):
    """
    Separate a binary leaf mask into individual leaf instances.

    Pipeline
    --------
    1. Connected components
    2. Proximity-merge close blobs (fixes fragmented thin leaves)
    3. For each merged blob → _blob_to_leaves (local-maxima + erosion watershed)
    4. Merge heavily-overlapping watershed fragments
    5. Drop fragments < 5 % of dominant leaf area
    """
    h, w          = image_bgr.shape[:2]
    total_pixels  = h * w
    mask_uint8    = (mask * 255).astype(np.uint8)

    # 1 % of image — low enough to catch small/narrow leaves
    if min_area is None:
        min_area = max(300, int(0.01 * total_pixels))

    # --- Step 1: connected components ---
    num_cc, cc_labels = cv2.connectedComponents(mask_uint8)

    cc_masks, cc_bboxes = [], []
    for lbl in range(1, num_cc):
        blob = (cc_labels == lbl).astype(np.uint8)
        if int(blob.sum()) < min_area:
            continue
        contours, _ = cv2.findContours(
            (blob * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            cc_masks.append(blob)
            cc_bboxes.append((x, y, bw, bh))

    # Last-resort fallback if nothing above min_area
    if not cc_masks:
        contours, _ = cv2.findContours(
            mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return [], []
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        blob = np.zeros_like(mask_uint8)
        cv2.drawContours(blob, [largest], -1, 1, -1)
        return [blob], [(x, y, bw, bh)]

    # --- Step 2: proximity-merge close blobs (fixes fragmented thin leaves) ---
    cc_masks, cc_bboxes = _merge_close_components(cc_masks, cc_bboxes, gap_px=20)

    # --- Step 3: split each blob into individual leaf instances ---
    final_masks, final_bboxes = [], []
    for blob, _ in zip(cc_masks, cc_bboxes):
        lmasks, lbboxes = _blob_to_leaves(blob, image_bgr, min_area, h, w)
        final_masks.extend(lmasks)
        final_bboxes.extend(lbboxes)

    if not final_masks:
        return [], []

    # --- Step 4: merge heavily-overlapping watershed fragments ---
    final_masks, final_bboxes = _merge_overlapping_leaves(
        final_masks, final_bboxes, overlap_thresh=0.25)

    # --- Step 5: drop tiny fragments (< 5 % of dominant leaf) ---
    if len(final_masks) > 1:
        max_area = max(int(np.sum(m)) for m in final_masks)
        kept = [(m, b) for m, b in zip(final_masks, final_bboxes)
                if int(np.sum(m)) >= 0.05 * max_area]
        if kept:
            final_masks, final_bboxes = zip(*kept)
            final_masks  = list(final_masks)
            final_bboxes = list(final_bboxes)

    return final_masks, final_bboxes


def smart_segment(image_bgr, deeplabv3_model=None, device=None):
    """
    Smart segmentation pipeline:
    1. Try DeepLabv3 first (if model available)
    2. Fallback to adaptive colour segmentation
    3. Separate individual leaf instances
    """
    import torch

    h, w = image_bgr.shape[:2]
    dl_mask = None

    if deeplabv3_model is not None and device is not None:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        image_rgb   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        augmented   = transform(image=image_rgb)
        input_t     = augmented["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            output  = deeplabv3_model(input_t)
            pred    = torch.argmax(output["out"], dim=1).squeeze(0).cpu().numpy()

        dl_mask     = cv2.resize(
            pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        dl_coverage = dl_mask.sum() / dl_mask.size

        if 0.05 < dl_coverage < 0.90:
            leaf_masks, bboxes = separate_leaves_advanced(dl_mask, image_bgr)
            return dl_mask, leaf_masks, bboxes

    color_mask = segment_leaves_adaptive(image_bgr)
    mask = (dl_mask if (dl_mask is not None and dl_mask.sum() > color_mask.sum())
            else color_mask)

    leaf_masks, bboxes = separate_leaves_advanced(mask, image_bgr)
    return mask, leaf_masks, bboxes
