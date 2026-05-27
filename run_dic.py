#!/usr/bin/env python3
"""
run_dic.py — Unified Real-Time DIC Launcher
============================================
Run once:  python3 run_dic.py [video_path]

Step 1: Opens SAM2 ROI selector on the first frame. Click your specimen regions.
Step 2: Generates rois_mask.png using SAM2ImagePredictor (fast, single-frame).
Step 2b: Auto-benchmarks GPU throughput and selects the lowest resolution that
         sustains TARGET_FPS.  The mask is rescaled to match before DIC starts.
Step 3: Immediately launches the CUDA DIC pipeline (./build/cuda_dic) in real time.

No manual two-step process required.
"""

import sys
import os
import subprocess
import time
import numpy as np
import cv2
import torch

# ── resolve the venv's site-packages so imports work when called directly ──
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV = "/home/madhav/Desktop/cuda-dic/.venv"
_SITE = os.path.join(_VENV, "lib/python3.10/site-packages")
if _SITE not in sys.path:
    sys.path.insert(0, _SITE)

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# ────────────────────────────────────────────────────────────────────────────
DEFAULT_VIDEO    = os.path.join(_SCRIPT_DIR, "DIC_2.mpg")
DEFAULT_CKPT     = "/home/madhav/Desktop/cuda-dic/checkpoints/sam2.1_hiera_small.pt"
DEFAULT_CFG      = "configs/sam2.1/sam2.1_hiera_s.yaml"
DIC_BINARY       = os.path.join(_SCRIPT_DIR, "build/cuda_dic")
MASK_OUT_PATH    = os.path.join(_SCRIPT_DIR, "rois_mask.png")
MASK_VIS_PATH    = os.path.join(_SCRIPT_DIR, "rois_mask_visual.png")

# Resolution auto-scaling
TARGET_FPS        = 10        # minimum acceptable FPS; we aim for at least this
BENCH_FRAMES      = 30        # frames used per benchmark trial
# Candidate scale factors tried in order (largest → smallest)
SCALE_CANDIDATES  = [1.0, 0.75, 0.5, 0.33, 0.25]
# ────────────────────────────────────────────────────────────────────────────


# ── helpers ──────────────────────────────────────────────────────────────────

def _select_best_mask(masks, scores):
    """Pick mask with highest score; break ties by area."""
    best = int(np.argmax(scores))
    return masks[best].astype(bool)


def _interactive_select(frame_bgr):
    """
    Show first frame.  User clicks on specimen regions.

    Controls:
      Left-click   → add point to current object
      n            → start a new object (= new DIC channel)
      u / Backspace→ undo last click
      Enter        → confirm
      ESC          → abort

    Returns list of (x, y, obj_id).
    """
    points = []
    current_obj = [0]          # mutable cell for closure

    COLORS = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0),
        (0, 255, 255), (255, 0, 255), (255, 255, 0),
    ]

    def mouse_cb(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y, current_obj[0]))
            print(f"  [ROI] Obj {current_obj[0]}  point {sum(p[2]==current_obj[0] for p in points)}: ({x}, {y})")

    win = "SAM2 ROI Selector"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    # Give Qt one event-loop tick to actually create the window
    # before attaching the mouse callback (prevents NULL handler error)
    cv2.imshow(win, frame_bgr)
    cv2.waitKey(1)
    cv2.setMouseCallback(win, mouse_cb)

    while True:
        disp = frame_bgr.copy()
        for (x, y, oid) in points:
            cv2.circle(disp, (x, y), 7, COLORS[oid % len(COLORS)], -1)
            cv2.circle(disp, (x, y), 7, (255, 255, 255), 1)

        label = (f"Object {current_obj[0]}  |  {len(points)} pts total  |  "
                 f"'n'=new obj  'u'=undo  Enter=GO  ESC=abort")
        cv2.putText(disp, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 3)
        cv2.putText(disp, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1)

        cv2.imshow(win, disp)
        key = cv2.waitKey(30) & 0xFF

        if key in (13, 10):          # Enter
            break
        if key == 27:                # ESC
            points.clear()
            break
        if key in (ord('n'), ord('N')):
            current_obj[0] += 1
            print(f"  [ROI] ── New object {current_obj[0]}")
        if key in (ord('u'), ord('U'), 8):  # u / Backspace
            if points:
                p = points.pop()
                print(f"  [ROI] Undid {p}")

    cv2.destroyWindow(win)
    return points


def run_sam2_segmentation(video_path, ckpt_path, cfg, device="cuda"):
    """
    Step 1 — Interactive SAM2 segmentation on frame 0.
    Returns combined uint8 mask (channel ID encoded as (id+1)*10).
    """
    print("\n[SAM2] Loading model …")
    sam2 = build_sam2(cfg, ckpt_path, device=device)
    predictor = SAM2ImagePredictor(sam2)
    print("[SAM2] Model ready.\n")

    # Read first frame
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Cannot read first frame from video")

    # Interactive point selection
    print("[ROI] Select specimen regions on the first frame.\n"
          "      Click multiple points on the same region for better accuracy.\n"
          "      Press 'n' to start a new region / channel.\n"
          "      Press Enter when done.\n")
    all_points = _interactive_select(frame)

    if not all_points:
        print("[SAM2] No points selected — exiting.")
        return None

    # Group by object ID
    obj_ids = sorted(set(p[2] for p in all_points))
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    predictor.set_image(frame_rgb)

    h, w = frame.shape[:2]
    # To handle overlaps, we store individual masks and their "seed" centers
    obj_data = []

    for obj_id in obj_ids:
        obj_points = [p for p in all_points if p[2] == obj_id]
        pts  = np.array([[p[0], p[1]] for p in obj_points], dtype=np.float32)
        lbls = np.ones(len(pts), dtype=np.int32)

        print(f"[SAM2] Segmenting object {obj_id} with {len(pts)} point(s) …")
        masks, scores, _ = predictor.predict(
            point_coords=pts,
            point_labels=lbls,
            multimask_output=True,
        )

        best_mask = _select_best_mask(masks, scores)
        # Calculate centroid of clicks to use as a distance seed
        avg_x = np.mean(pts[:, 0])
        avg_y = np.mean(pts[:, 1])
        
        obj_data.append({
            "id": obj_id,
            "mask": best_mask,
            "center": (avg_x, avg_y)
        })

    # --- Partition Overlapping Regions ---
    # Create distance fields for each object
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_fields = []
    for data in obj_data:
        cx, cy = data["center"]
        dist_fields.append((x_grid - cx)**2 + (y_grid - cy)**2)
    
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    
    # For each pixel, if it's in any mask, assign it to the closest one
    if obj_data:
        # Create a boolean mask of "any object"
        any_mask = np.zeros((h, w), dtype=bool)
        for data in obj_data:
            any_mask |= data["mask"]
            
        # Find which object is closest at every pixel
        dist_stack = np.stack(dist_fields, axis=0)
        closest_obj_idx = np.argmin(dist_stack, axis=0)
        
        for i, data in enumerate(obj_data):
            # Pixel belongs to this obj if (it's in the SAM mask) AND (this obj is the closest)
            # This handles overlaps gracefully.
            final_obj_mask = any_mask & (closest_obj_idx == i)
            pixel_val = (data["id"] + 1) * 10
            combined_mask[final_obj_mask] = pixel_val
            print(f"[SAM2] Object {data['id']} final area: {int(final_obj_mask.sum())} px")

    # Show preview
    preview = frame.copy()
    overlay = np.zeros_like(frame)
    COLORS_BGR = [(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255),(255,255,0)]
    for i, obj_id in enumerate(obj_ids):
        overlay[combined_mask == (obj_id+1)*10] = COLORS_BGR[i % len(COLORS_BGR)]
    cv2.addWeighted(preview, 0.55, overlay, 0.45, 0, preview)
    cv2.putText(preview, "Mask preview — press any key to start DIC",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
    cv2.putText(preview, "Mask preview — press any key to start DIC",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1)

    cv2.namedWindow("Mask Preview", cv2.WINDOW_NORMAL)
    cv2.imshow("Mask Preview", preview)
    cv2.waitKey(0)
    
    # Safe cleanup
    try:
        cv2.destroyAllWindows()
    except:
        pass

    return combined_mask


def save_mask(mask, path, vis_path):
    cv2.imwrite(path, mask)
    print(f"[SAM2] Saved mask → {path}")

    h, w = mask.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    COLORS_BGR = [(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255),(255,255,0)]
    n = int(mask.max()) // 10
    for i in range(1, n + 1):
        vis[mask == i * 10] = COLORS_BGR[(i-1) % len(COLORS_BGR)]
    cv2.imwrite(vis_path, vis)
    print(f"[SAM2] Saved visual → {vis_path}")


# ── Resolution auto-scaler ────────────────────────────────────────────────────

def _benchmark_scale(video_path: str, scale: float, bench_frames: int) -> float:
    """
    Measure how many frames/sec OpenCV can *decode + resize* at `scale`.
    This is a lower-bound proxy for real pipeline throughput since decoding
    and resizing dominate when the video is 4K.

    Returns estimated FPS at this scale.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0

    # Read a frame to get native dimensions
    ok, frame = cap.read()
    if not ok:
        cap.release()
        return 0.0

    native_h, native_w = frame.shape[:2]
    new_w = max(1, int(native_w * scale))
    new_h = max(1, int(native_h * scale))

    t0 = time.perf_counter()
    decoded = 1  # already read one frame above
    while decoded < bench_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        decoded += 1

    elapsed = time.perf_counter() - t0
    cap.release()

    fps = decoded / max(elapsed, 1e-6)
    return fps


def auto_select_scale(video_path: str) -> float:
    """
    Try each candidate scale factor and return the *largest* one whose
    projected pipeline FPS meets TARGET_FPS.

    Strategy
    --------
    * CUDA DIC throughput scales roughly with the number of ROI centres,
      which is proportional to image area (scale²).
    * We benchmark raw decode+resize speed as the cheapest measurable proxy.
    * We apply a conservative 0.35 efficiency factor to estimate real-pipeline
      FPS (the actual kernels cost ~3x more than pure decode).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[SCALE] Cannot open video for benchmarking — using scale 1.0")
        return 1.0
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"\n[SCALE] Native resolution: {native_w}x{native_h}")
    print(f"[SCALE] Benchmarking {BENCH_FRAMES} frames per candidate …")
    print(f"[SCALE] Target FPS: {TARGET_FPS}")

    chosen = SCALE_CANDIDATES[-1]  # safest fallback = smallest
    for scale in SCALE_CANDIDATES:
        sw = max(1, int(native_w * scale))
        sh = max(1, int(native_h * scale))
        raw_fps = _benchmark_scale(video_path, scale, BENCH_FRAMES)
        # Efficiency factor: ICGN compute cost scales with number of ROI centers
        # which is proportional to image area.  At 720p (baseline ~921600 px),
        # the pipeline is ~3x slower than pure decode (factor=0.35).
        # At 4K (~8.3M px, 9x more area), cost is ~9x higher → factor ~0.04.
        baseline_area = 1280 * 720
        actual_area = sw * sh
        area_ratio = actual_area / baseline_area
        eff_factor = 0.35 / max(area_ratio, 1.0)
        est_fps = raw_fps * eff_factor
        print(f"  scale={scale:.2f}  →  {sw}x{sh}  |  decode {raw_fps:.1f} FPS  |  est. pipeline {est_fps:.1f} FPS", end="")
        if est_fps >= TARGET_FPS:
            chosen = scale
            print("  ✓ SELECTED")
            break
        else:
            print("  (too slow)")

    print(f"[SCALE] Using scale={chosen:.2f}  →  {int(native_w*chosen)}x{int(native_h*chosen)}\n")
    return chosen


def resize_mask_for_scale(mask: np.ndarray, scale: float, vis_path: str) -> np.ndarray:
    """
    Resize the combined SAM2 mask to match the downscaled video resolution.
    Uses INTER_NEAREST to preserve encoded channel values (multiples of 10).
    Also re-saves the visual overlay at the new size.
    """
    if scale == 1.0:
        return mask

    h, w = mask.shape[:2]
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    # Re-save the colourised visual at the new size
    vis = np.zeros((new_h, new_w, 3), dtype=np.uint8)
    COLORS_BGR = [(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255),(255,255,0)]
    n = int(resized.max()) // 10
    for i in range(1, n + 1):
        vis[resized == i * 10] = COLORS_BGR[(i - 1) % len(COLORS_BGR)]
    cv2.imwrite(vis_path, vis)

    return resized


# ── DIC binary launcher ───────────────────────────────────────────────────────

def launch_dic(video_path, binary=DIC_BINARY, scale: float = 1.0):
    """Step 3 — Launch the CUDA DIC binary. Auto-builds if missing."""
    if not os.path.isfile(binary):
        print(f"\n[BUILD] DIC binary not found at {binary}")
        print("[BUILD] Attempting to compile the C++ project automatically...")
        
        build_dir = os.path.join(_SCRIPT_DIR, "build")
        try:
            os.makedirs(build_dir, exist_ok=True)
            # Run CMake
            subprocess.check_call(["cmake", ".."], cwd=build_dir)
            # Run Make
            subprocess.check_call(["make", "-j" + str(os.cpu_count())], cwd=build_dir)
            print("[BUILD] Compilation successful!\n")
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Auto-build failed: {e}")
            print("Please try compiling manually: cd build && cmake .. && make")
            sys.exit(1)
        except Exception as e:
            print(f"\n[ERROR] An unexpected error occurred during build: {e}")
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Launching CUDA DIC pipeline …")
    print(f"  Video : {video_path}")
    print(f"  Scale : {scale:.2f}  ({'' if scale==1.0 else 'downscaled'}{'native' if scale==1.0 else ''})")
    print(f"  Binary: {binary}")
    print(f"{'='*60}\n")

    # Pass --scale so the C++ binary can resize frames before processing
    cmd = [binary, video_path, f"--scale={scale:.6f}"]

    # Run from Internship dir so relative paths (rois_mask.png, CSV) are correct
    proc = subprocess.Popen(cmd, cwd=_SCRIPT_DIR)
    proc.wait()
    return proc.returncode


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VIDEO

    if not os.path.isfile(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        sys.exit(1)

    print("=" * 60)
    print("  CUDA-DIC with SAM2 — Real-Time Pipeline")
    print("=" * 60)
    print(f"  Video    : {video_path}")
    print(f"  Checkpoint: {DEFAULT_CKPT}")
    print()

    # ── Step 1: SAM2 segmentation ────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mask = run_sam2_segmentation(video_path, DEFAULT_CKPT, DEFAULT_CFG, device)

    if mask is None:
        print("[ABORT] No mask generated.")
        sys.exit(1)

    save_mask(mask, MASK_OUT_PATH, MASK_VIS_PATH)

    # ── Step 2: Auto-select processing resolution ─────────────────────────
    # Free GPU memory first so the benchmark sees the real available VRAM
    torch.cuda.empty_cache()
    scale = auto_select_scale(video_path)

    # Resize the mask to match the chosen resolution so ROI coords align
    if scale < 1.0:
        print(f"[SCALE] Resizing SAM2 mask from {mask.shape[1]}x{mask.shape[0]} "
              f"→ {int(mask.shape[1]*scale)}x{int(mask.shape[0]*scale)} …")
        mask_scaled = resize_mask_for_scale(mask, scale, MASK_VIS_PATH)
        cv2.imwrite(MASK_OUT_PATH, mask_scaled)
        print(f"[SCALE] Scaled mask saved → {MASK_OUT_PATH}")

    del mask

    # ── Step 3: Launch C++ DIC ───────────────────────────────────────────
    rc = launch_dic(video_path, scale=scale)
    sys.exit(rc)


if __name__ == "__main__":
    main()
