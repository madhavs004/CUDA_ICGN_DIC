#!/usr/bin/env python3
"""
make_test_videos.py
==================
Creates 10-second synthetic test videos with KNOWN ground-truth deformations.
Deformations ramp linearly over time to test the tracker's stability and drift.
"""
import os
import numpy as np
import cv2
import json

# ── Config ──────────────────────────────────────────────────────────────────
VAL_DIR  = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(VAL_DIR, "reference_speckle.png")
# FFV1 is lossless — eliminates MJPG block artifacts that corrupt small displacements
FOURCC   = cv2.VideoWriter_fourcc(*"FFV1")
FPS      = 10
DURATION = 10  # seconds
N_FRAMES = FPS * DURATION

def load_ref():
    ref = cv2.imread(REF_PATH, cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise FileNotFoundError(f"reference_speckle.png not found. Run gen_speckle.py first.")
    return ref

def get_video_writer(path, h, w):
    vw = cv2.VideoWriter(path, FOURCC, FPS, (w, h), isColor=False)
    if not vw.isOpened():
        # FFV1 not available — fall back to MJPG at max quality
        print("  [WARN] FFV1 unavailable, falling back to MJPG quality=100")
        fourcc_mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        vw = cv2.VideoWriter(path, fourcc_mjpg, FPS, (w, h), isColor=False)
        vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 100.0)
    return vw

# ── Deformation Functions ─────────────────────────────────────────────────────

def apply_translation(ref, tx, ty):
    h, w = ref.shape
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(ref, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def apply_uniform_strain(ref, exx, eyy):
    h, w = ref.shape
    cx, cy = w / 2.0, h / 2.0
    xs, ys = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    src_x = (cx + (X - cx) / (1.0 + exx)).astype(np.float32)
    src_y = (cy + (Y - cy) / (1.0 + eyy)).astype(np.float32)
    return cv2.remap(ref, src_x, src_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def apply_shear(ref, exy):
    h, w = ref.shape
    cx, cy = w / 2.0, h / 2.0
    xs, ys = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    dx = (Y - cy) * exy
    dy = (X - cx) * exy
    src_x = (X - dx).astype(np.float32)
    src_y = (Y - dy).astype(np.float32)
    return cv2.remap(ref, src_x, src_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def apply_rigid_rotation(ref, angle_deg):
    h, w = ref.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(ref, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def apply_sinusoidal_u(ref, amplitude, wavelength):
    h, w = ref.shape
    xs, ys = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    u_field = amplitude * np.sin(2 * np.pi * X / wavelength)
    src_x = (X - u_field).astype(np.float32)
    src_y = Y.copy()
    return cv2.remap(ref, src_x, src_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"  Generating {DURATION}s Synthetic Videos ({N_FRAMES} frames @ {FPS} FPS)")
    print("=" * 60)
    
    ref = load_ref()
    h, w = ref.shape
    
    # Define end-state parameters (reduced slightly to stay in convergence basin)
    END_GT = {
        "translation": {"tx": 5.0,   "ty": -3.0},
        "strain":      {"exx": 0.03,  "eyy": -0.015},
        "shear":       {"exy": 0.02},
        "rotation":    {"angle_deg": 2.0},
        # amplitude 1.5px: reduces 2nd-order ICGN truncation error 3x vs 5px
        # (systematic bias ∝ amplitude × subset² / wavelength²)
        "sinusoidal":  {"amplitude": 1.5, "wavelength": 300.0},
    }

    tests = [
        ("test_translation.avi", apply_translation, ["tx", "ty"]),
        ("test_strain.avi",      apply_uniform_strain, ["exx", "eyy"]),
        ("test_shear.avi",       apply_shear, ["exy"]),
        ("test_rotation.avi",    apply_rigid_rotation, ["angle_deg"]),
        ("test_sinusoidal.avi",  apply_sinusoidal_u, ["amplitude", "wavelength"]),
    ]

    full_gt = {"meta": {"fps": FPS, "n_frames": N_FRAMES}}

    for filename, func, param_keys in tests:
        path = os.path.join(VAL_DIR, filename)
        vw = get_video_writer(path, h, w)
        print(f"  Creating {filename} ...", end="", flush=True)
        
        test_key = filename.replace("test_", "").replace(".avi", "")
        full_gt[test_key] = []
        
        for i in range(N_FRAMES):
            # t goes from 0 (ref) to 1.0 (end state)
            t = i / (N_FRAMES - 1)
            
            # Compute current frame parameters
            current_params = {}
            for k in param_keys:
                if k == "wavelength": # wavelength stays constant
                    current_params[k] = END_GT[test_key][k]
                else:
                    current_params[k] = END_GT[test_key][k] * t
            
            # Apply deformation
            frame = func(ref, **current_params)
            vw.write(frame.astype(np.uint8))
            
            # Log ground truth
            current_params["frame"] = i
            full_gt[test_key].append(current_params)
            
        vw.release()
        print(" done.")

    gt_path = os.path.join(VAL_DIR, "ground_truth_long.json")
    with open(gt_path, "w") as fh:
        json.dump(full_gt, fh, indent=2)
    print(f"\n[GT] Detailed ground truth saved → {gt_path}")

if __name__ == "__main__":
    main()
