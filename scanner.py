"""
Smart Document Scanner
======================
Detects a document in an image, corrects perspective distortion,
and produces a clean, flat, high-contrast scan.

Usage:
    python scanner.py --image <path>          # scan single image
    python scanner.py --image <path> --debug  # show intermediate steps
    python scanner.py --batch <folder>        # scan all images in folder
"""

import cv2
import numpy as np
import argparse
import os
import sys
from pathlib import Path


# ──────────────────────────────────────────────
# UTILITY FUNCTIONS
# ──────────────────────────────────────────────

def order_points(pts):
    """
    Order 4 corner points as: [top-left, top-right, bottom-right, bottom-left].
    This is required for a consistent perspective transform.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left  → smallest sum
    rect[2] = pts[np.argmax(s)]   # bot-right → largest sum
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right → smallest diff
    rect[3] = pts[np.argmax(diff)]  # bot-left  → largest diff
    return rect


def four_point_transform(image, pts):
    """
    Apply a perspective (bird's-eye) transform to the region
    defined by the 4 corner points, producing a top-down view.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Compute output width: max of top edge and bottom edge
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    # Compute output height: max of left edge and right edge
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    # Destination points (flat rectangle)
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    # Compute and apply the perspective transform matrix
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def preprocess(image):
    """
    Convert to grayscale, apply Gaussian blur to reduce noise,
    then run Canny edge detection.
    Returns the edge map.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, threshold1=75, threshold2=200)
    return edged


def find_document_contour(edged):
    """
    Find the largest 4-sided contour in the edge map — assumed to be
    the document boundary.
    Returns the 4-point contour or None if not found.
    """
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for c in contours:
        # Approximate the contour to a polygon
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx

    return None


def enhance_scan(warped):
    """
    Post-process the warped image for a clean scanned look:
    - Convert to grayscale
    - Apply adaptive thresholding (handles uneven lighting)
    Returns the enhanced image.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    scanned = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=10
    )
    return scanned


def show_debug(title, image):
    """Display an intermediate step in a named window."""
    cv2.imshow(title, image)
    cv2.waitKey(0)


# ──────────────────────────────────────────────
# CORE PIPELINE
# ──────────────────────────────────────────────

def scan_document(image_path, debug=False):
    """
    Full pipeline:
      1. Load image
      2. Preprocess (grayscale → blur → Canny edges)
      3. Detect document contour
      4. Perspective-correct (bird's-eye view)
      5. Enhance (adaptive threshold)
      6. Return final scanned image
    """
    # Step 1: Load
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    orig = image.copy()

    # Resize for processing (keeps aspect ratio, speeds up detection)
    h, w = image.shape[:2]
    scale = 800.0 / max(h, w)
    resized = cv2.resize(image, (int(w * scale), int(h * scale)))
    ratio = h / float(resized.shape[0])

    if debug:
        show_debug("1. Original (resized)", resized)

    # Step 2: Preprocess
    edged = preprocess(resized)

    if debug:
        show_debug("2. Edge Detection (Canny)", edged)

    # Step 3: Find document contour
    screen_cnt = find_document_contour(edged)

    if screen_cnt is None:
        print("[WARNING] Could not detect a clear 4-sided document boundary.")
        print("          Returning perspective-corrected full image as fallback.")
        h_r, w_r = resized.shape[:2]
        screen_cnt = np.array([[0, 0], [w_r, 0], [w_r, h_r], [0, h_r]], dtype="float32")
        screen_cnt = screen_cnt.reshape(4, 1, 2).astype("int32")

    if debug:
        contour_img = resized.copy()
        cv2.drawContours(contour_img, [screen_cnt], -1, (0, 255, 0), 3)
        show_debug("3. Document Contour Detected", contour_img)

    # Step 4: Perspective transform (scale points back to original size)
    pts = screen_cnt.reshape(4, 2) * ratio
    warped = four_point_transform(orig, pts)

    if debug:
        show_debug("4. Perspective Corrected", warped)

    # Step 5: Enhance
    scanned = enhance_scan(warped)

    if debug:
        show_debug("5. Final Scanned Output", scanned)
        cv2.destroyAllWindows()

    return scanned


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

def process_single(image_path, debug=False, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    fname = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{fname}_scanned.png")

    print(f"[INFO] Processing: {image_path}")
    scanned = scan_document(image_path, debug=debug)
    cv2.imwrite(out_path, scanned)
    print(f"[INFO] Saved → {out_path}")
    return out_path


def process_batch(folder, output_dir="output"):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    files = [f for f in Path(folder).iterdir() if f.suffix.lower() in exts]
    if not files:
        print(f"[ERROR] No image files found in: {folder}")
        return
    for f in files:
        try:
            process_single(str(f), debug=False, output_dir=output_dir)
        except Exception as e:
            print(f"[ERROR] Failed on {f.name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Smart Document Scanner using OpenCV")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single input image")
    group.add_argument("--batch", help="Path to folder of images for batch scanning")
    parser.add_argument("--debug", action="store_true", help="Show step-by-step processing windows")
    parser.add_argument("--output", default="output", help="Output directory (default: output/)")
    args = parser.parse_args()

    if args.image:
        process_single(args.image, debug=args.debug, output_dir=args.output)
    elif args.batch:
        process_batch(args.batch, output_dir=args.output)


if __name__ == "__main__":
    main()
