#!/usr/bin/env python3
"""
gen_speckle.py
==============
Generates a realistic synthetic speckle pattern (640×480) used as the
reference image for all ICGN validation tests.

Output: validation/reference_speckle.png
"""
import numpy as np
import cv2
import os

def generate_speckle(width=640, height=480, seed=42,
                     n_speckles=5000, speckle_radius=(2, 8),
                     background=100):
    """
    Simulate a painted speckle pattern as used in physical DIC experiments.
    - Random dark spots (speckles) on a grey background
    - Gaussian blurred for realism (sub-pixel smoothness)
    """
    rng = np.random.default_rng(seed)

    # Start with mid-grey background + very low noise (preserves gradient quality)
    img = np.full((height, width), background, dtype=np.float32)
    img += rng.normal(0, 1.5, img.shape).astype(np.float32)

    # Paint circular speckles with varied sizes (2–8 px radius)
    for _ in range(n_speckles):
        cx = rng.integers(0, width)
        cy = rng.integers(0, height)
        r  = rng.integers(speckle_radius[0], speckle_radius[1] + 1)
        intensity = rng.integers(10, 60)   # dark speckle
        cv2.circle(img, (cx, cy), r, float(intensity), -1)

    # Gaussian blur: sigma=1.5 ensures speckle edges are well-resolved by texture
    # hardware interpolation — critical for subpixel accuracy
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=1.5, sigmaY=1.5)

    # Normalise to [0, 255]
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "reference_speckle.png")

    speckle = generate_speckle()
    cv2.imwrite(out_path, speckle)
    print(f"[gen_speckle] Saved {speckle.shape[1]}×{speckle.shape[0]} speckle → {out_path}")

    # Quick quality check: standard deviation (should be > 20 for good DIC)
    std = float(speckle.std())
    mean = float(speckle.mean())
    print(f"[gen_speckle] mean={mean:.1f}, std={std:.1f}  (want std > 20)")
    if std < 20:
        print("  ⚠  Low contrast speckle — DIC accuracy will be poor!")
    else:
        print("  ✅ Speckle quality OK")
