# CUDA-ICGN-DIC: Real-Time Segmentation-Guided Digital Image Correlation

> **A GPU-accelerated, SAM2-guided Digital Image Correlation pipeline implementing the Inverse Compositional Gauss-Newton (ICGN) algorithm for full-field, multi-object displacement and strain analysis from video sequences.**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [DIC Theory and Implementation](#3-dic-theory-and-implementation)
4. [ICGN Algorithm — Deep Dive](#4-icgn-algorithm--deep-dive)
5. [ZNSSD Similarity Criterion](#5-znssd-similarity-criterion)
6. [Validation Framework](#6-validation-framework)
7. [FPS Optimization Strategies](#7-fps-optimization-strategies)
8. [Multi-Object DIC via SAM2 Segmentation](#8-multi-object-dic-via-sam2-segmentation)
9. [GUI and Visualization](#9-gui-and-visualization)
10. [Current Limitations](#10-current-limitations)
11. [Future Improvements](#11-future-improvements)
12. [Repository Structure](#12-repository-structure)
13. [Installation and Usage](#13-installation-and-usage)
14. [Results and Validation Outputs](#14-results-and-validation-outputs)
15. [Engineering Design Decisions](#15-engineering-design-decisions)

---

## 1. Project Overview

### 1.1 Problem Statement

Digital Image Correlation (DIC) is a full-field optical metrology technique that tracks the deformation of a surface by correlating image subsets between a reference frame and a deformed frame. It is widely used in experimental mechanics, structural health monitoring, and materials science to measure displacement and strain fields non-invasively.

The core challenge: **real-time DIC on high-resolution video is computationally intractable on a CPU.** A standard 1080p frame with a 10-pixel step size produces ~20,000 subset correlation problems per frame — each requiring iterative nonlinear optimization over a 6-parameter affine warp. At 30 FPS, this demands roughly 600,000 ICGN solves per second. CPU implementations typically achieve 1–5 FPS at best, making live feedback impossible.

This project addresses that challenge by implementing the entire DIC pipeline on CUDA, achieving **~160–200 FPS** on a V100 GPU on 1024×1024 video.

### 1.2 Why Real-Time DIC is Difficult

Real-time DIC is difficult for several compounding reasons:

| Challenge | Details |
|---|---|
| **Subset density** | A 1024×1024 image with step=10 yields ~10,000 ROI centers, each requiring independent ICGN iteration |
| **Iterative solver** | ICGN requires 20–50 Newton steps per subset per frame — not a single-pass operation |
| **Subpixel interpolation** | Accurate displacement requires cubic interpolation from a 4×4 neighborhood — 16 texture reads per pixel |
| **Data dependencies** | Warp composition requires a 3×3 matrix inverse per subset; Hessian inverse requires 6×6 Gauss-Jordan elimination |
| **Memory bandwidth** | All subsets read from the same shared texture; access patterns are scattered and stride-irregular |
| **Re-referencing overhead** | Periodic reference frame updates require re-precomputing Hessians and SDIs for all centers |

### 1.3 Why Segmentation-Guided DIC Is Useful

Traditional DIC processes the entire frame uniformly, wasting computation on background pixels that carry no deformation information. This project integrates **SAM2 (Segment Anything Model 2)** to restrict DIC tracking to *only* the interior of segmented specimen regions.

Benefits:
- **Fewer active subsets** → faster per-frame ICGN passes
- **Multi-object isolation** → independent strain fields per segmented object
- **Noise reduction** → background clutter and static regions do not pollute measurements
- **Channel-tagged exports** → CSV data carries a `RegionID` per measurement point for downstream analysis

### 1.4 Key Features

- **CUDA ICGN solver** with precomputed Hessian inverses and steepest-descent images
- **4-point Richardson extrapolation** for O(h⁴) gradient precision
- **Cubic Hermite (Catmull-Rom) subpixel interpolation** on GPU texture memory
- **SAM2-guided ROI masking** with dynamic mask warping every 5 frames
- **Cumulative displacement tracking** across periodic re-referencing events
- **O(1) IDW strain interpolation** via spatial CSR grid (500× faster than brute-force)
- **Adaptive cold/warm iteration** — 50 iterations on cold frames, 20 on warm frames
- **Multi-channel strain export** to `multi_channel_results.csv`
- **Synthetic validation suite** — 5 ground-truth deformation tests with RMSE reporting

### 1.5 Current Capabilities

| Metric | Value |
|---|---|
| Target GPU | NVIDIA V100 / RTX-class (sm_70+) |
| Average FPS (1024×1024) | ~160–200 FPS (V100 DGX benchmark) |
| Subset size | 31×31 pixels |
| Step size | 10 pixels |
| Convergence threshold | 1×10⁻⁴ px |
| Translation RMSE | **0.018 px** (synthetic validation, May 2026) |
| Uniform strain RMSE (EXX) | **0.006** |
| Shear RMSE (EXY) | **0.002** |
| Rotation RMSE | **0.002°** |
| Sinusoidal displacement RMSE | **0.027 px** (all tests PASS) |

---

## 2. System Architecture

### 2.1 Full Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        OFFLINE PREPARATION                          │
│                                                                     │
│  sam2_roi_extractor_v2.py                                           │
│  ┌─────────────────────────────────────────────────────┐            │
│  │  User clicks object points in video frame           │            │
│  │  SAM2 generates segmentation masks                  │            │
│  │  Multi-object masks encoded as rois_mask.png        │            │
│  │  (pixel value 10 = ch0, 20 = ch1, 30 = ch2, ...)    │            |
│  └─────────────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────┘
                               │
                               ▼  rois_mask.png
┌─────────────────────────────────────────────────────────────────────┐
│                        RUNTIME PIPELINE (main.cpp)                  │
│                                                                     │
│  1. VIDEO DECODE          OpenCV VideoCapture → frame               │
│     └─ Optional downscale (--scale=0.5 etc.)                        │
│                                                                     │
│  2. GPU UPLOAD            cudaMemcpy2D → d_ref_u8 / d_cur_u8        │
│     └─ Pitched 2D allocation for coalesced access                   │
│                                                                     │
│  3. TEXTURE BINDING       makeTex2D_u8 → cudaTextureObject_t        │
│     └─ Hardware bilinear + normalized float reads                   │
│                                                                     │
│  4. ROI INITIALIZATION    SAM2_ROI_Loader::filter_rois_by_mask      │
│     └─ Grid centers filtered by rois_mask.png                       │
│                                                                     │
│  5. ICGN PRECOMPUTE       precompute_icgn (once per ref frame)      │
│     ├─ Compute f_mean, f_norm per subset                            │
│     ├─ 4-pt Richardson gradients → SD images                        │
│     └─ Build + invert 6×6 Hessian per subset                        │
│                                                                     │
│  6. ICGN ITERATE          run_icgn (every frame)                    │
│     ├─ Warp current frame subsets by current params                 │
│     ├─ Compute ZNSSD residual                                       │
│     ├─ Accumulate b-vector: Σ SDI·residual                          │
│     ├─ Update: dp = H_inv · b                                       │
│     └─ Compose warp: W_new = W_old ∘ W_dp⁻¹                         │
│                                                                     │
│  7. SCATTER TO FIELD      scatter_params_to_fields                  │
│     └─ Write (u,v,exx,eyy,exy) at center coordinates                │
│                                                                     │
│  8. MASK WARP (every 5f)  SAM2_ROI_Loader::warp_mask_by_disp        │
│     ├─ Compute total disp = cumulative + incremental                │
│     ├─ Forward-scatter warp of original mask                        │
│     └─ Morphological closing to fill scatter gaps                   │
│                                                                     │
│  9. IDW INTERPOLATION     interpolate_strain_dense_grid             │
│     └─ Spatial-grid IDW: O(~49) ops/pixel vs O(N) brute force       │
│                                                                     │
│  10. RE-REFERENCING (every 20f)                                     │
│      ├─ Accumulate ICGN params into h_params_cumulative             │
│      ├─ Accumulate d_u/d_v into d_u_cumulative                      │
│      ├─ Swap ref/cur GPU buffers                                    │
│      └─ Reprecompute Hessians with new reference                    │
│                                                                     │
│  11. VISUALIZATION        OpenCV heatmap overlay                    │
│      └─ JET colormap strain, mask overlay, channel dots             │
│                                                                     │
│  12. CSV EXPORT           multi_channel_results.csv (every 10f)     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 Module Interaction

```
┌──────────────────┐        ┌───────────────────────┐
│  main.cpp        │◄──────►│  sam2_roi_loader_v2   │
│  (orchestrator)  │        │  .hpp                 │
│                  │        │  - filter_rois_by_mask│
│  - Main loop     │        │  - generate_grid_rois │
│  - Re-referencing│        │  - warp_mask_by_disp  │
│  - Warp compose  │        └───────────────────────┘
│  - CSV export    │
│  - Visualization │        ┌───────────────────────┐
│                  │◄──────►│  dic_kernels.cu/.hpp  │
└──────────────────┘        │  (CUDA kernels)       │
                            │  - precompute_icgn    │
                            │  - run_icgn           │
                            │  - scatter_params     │
                            │  - interpolate_strain │
                            │  - spatial grid IDW   │
                            │  - accumulate_disp    │
                            └───────────────────────┘

                            ┌───────────────────────┐
                            │  strain_kernels.cu    │
                            │  - compute_strain_gpu │
                            │    (finite diff)      │
                            └───────────────────────┘

                            ┌───────────────────────┐
                            │  sam2_roi_extractor   │
                            │  _v2.py (offline)     │
                            │  - SAM2 inference     │
                            │  - mask generation    │
                            └───────────────────────┘
```

### 2.3 GPU Memory Layout

| Buffer | Type | Allocation | Purpose |
|---|---|---|---|
| `d_ref_u8` | `uint8_t*` | `cudaMallocPitch` | Reference frame grayscale |
| `d_cur_u8` | `uint8_t*` | `cudaMallocPitch` | Current frame grayscale |
| `d_u`, `d_v` | `float*` | `cudaMallocPitch` | Incremental displacement (resets each reref) |
| `d_u_cumulative`, `d_v_cumulative` | `float*` | `cudaMallocPitch` | Total disp from frame 0 (never resets) |
| `d_u_total`, `d_v_total` | `float*` | `cudaMallocPitch` | Temp: cumulative + incremental |
| `d_u_sparse`, `d_v_sparse` | `float*` | `cudaMallocPitch` | Scattered center displacements |
| `d_exx/eyy/exy_sparse` | `float*` | `cudaMallocPitch` | Strain at center positions |
| `d_exx/eyy/exy` | `float*` | `cudaMallocPitch` | Dense interpolated strain fields |
| `d_params` | `ICGNParams*` | `cudaMalloc` | 6-param warp per center (float[6]) |
| `d_precomp` | `ICGNPrecomp*` | `cudaMalloc` | H_inv[36], f_mean, f_norm per center |
| `d_sdi_store` | `float*` | `cudaMalloc` | Steepest descent images (N×31×31×6) |
| `d_centers` | `cuda_int2*` | `cudaMalloc` | ROI center (x,y) pairs |

### 2.4 CPU/GPU Workflow per Frame

```
CPU                                 GPU
 │                                   │
 ├─ cap >> frame (OpenCV decode)     │
 ├─ cv::resize if scale < 1          │
 ├─ cv::cvtColor BGR→Gray            │
 │                                   │
 ├─ cudaMemcpy2D ──────────────────► d_cur_u8
 │                                   │
 │                                   ├─ makeTex2D_u8 (texCur)
 │                                   ├─ run_icgn ← iterative ICGN
 │                                   ├─ scatter_params_to_fields
 │                                   ├─ interpolate_displacement_dense
 │                                   ├─ [every 5f] add_displacement_fields
 │                                   ├─ interpolate_strain_dense_grid
 │                                   │
 ├─ [every 5f] cudaMemcpy2D ◄──────── d_u_total, d_v_total (for mask warp)
 ├─ [every 5f] warp_mask_by_disp (CPU, OpenCV)
 ├─ [every 5f] filter_rois_by_mask → update nCenters
 │                                   │
 ├─ [every 10f] cudaMemcpy ◄──────── d_params (for CSV)
 ├─ [every 10f] write CSV rows       │
 │                                   │
 ├─ cudaMemcpy2D ◄────────────────── d_exx/eyy/exy (active strain channel)
 ├─ OpenCV heatmap rendering         │
 └─ cv::imshow                       │
```

---

## 3. DIC Theory and Implementation

### 3.1 What is Local DIC?

Digital Image Correlation operates by dividing the reference image into small overlapping windows called **subsets** (also known as correlation windows or patches). For each subset centred at position `(x₀, y₀)`, the algorithm finds the deformation parameters that best map it onto a corresponding patch in the deformed (current) image.

**Local DIC** solves each subset independently — there is no spatial coupling between neighbouring subsets. This is in contrast to **global DIC**, which enforces kinematic continuity across the entire domain as a regularisation constraint. Local DIC:

- Is trivially parallelisable → ideal for GPU
- Requires no mesh or finite-element structure
- Can handle large localised deformations without mesh distortion
- Produces scattered point measurements that must be interpolated to obtain dense fields

### 3.2 Subset Tracking and the Shape Function

Each subset is defined by its centre `c = (x₀, y₀)` and half-width `h = subset/2`. Under a **first-order deformation model**, the mapping of reference pixel `(x₀+Δx, y₀+Δy)` to the current frame is:

```
x' = x₀ + u + (1 + uₓ)·Δx + u_y·Δy
y' = y₀ + v + vₓ·Δx + (1 + v_y)·Δy
```

The six unknown parameters **p** = `{u, v, uₓ, u_y, vₓ, v_y}`:

| Parameter | Physical Meaning |
|---|---|
| `u` | Horizontal translation |
| `v` | Vertical translation |
| `uₓ = ∂u/∂x` | Horizontal normal strain component |
| `u_y = ∂u/∂y` | Shear (horizontal) |
| `vₓ = ∂v/∂x` | Shear (vertical) |
| `v_y = ∂v/∂y` | Vertical normal strain component |

In homogeneous matrix form:

```
W(p) = | 1+uₓ   u_y   u |
       |  vₓ   1+v_y  v |
       |   0     0    1 |
```

Strain is extracted directly from converged parameters:

```
εxx = uₓ            (horizontal normal strain)
εyy = v_y            (vertical normal strain)
εxy = ½(u_y + vₓ)   (engineering shear strain)
```

### 3.3 Subpixel Interpolation

Two interpolation layers are used:

**Hardware bilinear (CUDA texture):** Texture object bound with `cudaFilterModeLinear` for fast in-iteration sampling.

**Cubic Hermite / Catmull-Rom on 4×4 neighbourhood:** The `cubicInterpolate2D` kernel uses the Keys kernel with `a = −0.5`:

```
k(x) = (a+2)|x|³ − (a+3)|x|² + 1,    |x| < 1
     = a|x|³ − 5a|x|² + 8a|x| − 4a,  1 ≤ |x| < 2
     = 0,                               |x| ≥ 2
```

### 3.4 Incremental Tracking and Re-Referencing

Every `reref_interval = 20` frames, the current frame becomes the new reference. Warp parameters are composed with cumulative totals:

```cpp
// Matrix composition: W_final = W_incr ∘ W_total
res.ux = (1 + incr.ux) * (1 + total.ux) + incr.uy * total.vx - 1;
res.uy = (1 + incr.ux) * total.uy + incr.uy * (1 + total.vy);
res.u  = (1 + incr.ux) * total.u  + incr.uy * total.v + incr.u;
```

Cumulative displacement fields `d_u_cumulative / d_v_cumulative` are accumulated before reset so the mask warping system can track objects across the entire video without losing the total motion history.

---

## 4. ICGN Algorithm — Deep Dive

### 4.1 Why ICGN Was Chosen

| Method | Hessian Cost | Per-frame Cost |
|---|---|---|
| **FAGN** (Forward-Additive GN) | Rebuilt every frame | O(N · subset² · iters) |
| **ICGN** (Inverse Compositional GN) | **Once per reference frame** | O(N · subset² · iters) — Hessian free |

ICGN precomputes the 6×6 Hessian inverse and steepest descent images once per reference frame. During iteration, only the residual b-vector is recomputed. For 10,000+ subsets at 20 FPS, this eliminates the dominant bottleneck.

### 4.2 Hessian Precomputation

For each subset, the steepest descent image (SDI) at pixel `i` is the 6-vector:

```
SD[i] = [Tx, Ty, Tx·Δx, Ty·Δx, Tx·Δy, Ty·Δy] / f_norm
```

where `Tx, Ty` are image gradients computed via **4-point Richardson extrapolation**:

```
Tx = (-f(x+2) + 8f(x+1) - 8f(x-1) + f(x-2)) / 12
Ty = (-f(y+2) + 8f(y+1) - 8f(y-1) + f(y-2)) / 12
```

This achieves O(h⁴) gradient accuracy vs O(h²) for the standard 2-point stencil — the primary driver of subpixel precision.

The 6×6 Hessian is `H = Σ SDᵀ·SD` and is inverted once via `invert6x6` (Gauss-Jordan with partial pivoting). Singular subsets (pivot < 1e-8) have their inverse zeroed → `dp = 0`, graceful no-op.

### 4.3 Iteration Kernel — per Frame

```
FOR each subset (one CUDA block of 256 threads):
  1. Load current warp params s_p
  2. Warp subset into current frame → compute g_mean, g_norm
  3. Reject if g_norm < 0.1 (low-contrast current window)
  4. Compute residual r = g_tilde - f_tilde per pixel (ZNSSD)
  5. Accumulate b[k] = Σ SD[i][k] * r[i]
  6. Compute dp = H_inv · b  (6-vector update)
  7. W_new = W_old ∘ W_dp⁻¹  (exact compositional update)
  8. Guard: ||dp|| > 5.0 → reset to zero
  9. ||dp|| < threshold → mark converged
```

### 4.4 Convergence Parameters

| Parameter | Value | Rationale |
|---|---|---|
| `conv_threshold` | `1e-4` px | Excellent subpixel precision |
| `cold_iters` | 50 | First frame / post-reref (params = 0) |
| `warm_iters` | 20 | Subsequent frames (warm start) |
| `MAX_DP` guard | 5.0 | Prevents divergence propagation |
| `reref_interval` | 20 frames | Balances drift vs. recomputation cost |

The 20-frame reref interval means 19/20 frames use the fast warm path (20 iters), with only 1/20 frames triggering the 50-iteration cold solve.

### 4.5 Known Failure Cases

| Failure | Cause | Effect |
|---|---|---|
| Singular Hessian | Uniform-intensity subset | Skipped gracefully (dp=0) |
| Low g_norm | Motion blur / out-of-mask | Marked done, no update |
| Large displacement | Exceeds convergence basin | Params reset to zero |
| Accumulated drift | Warp composition over many reref events | Slow RMSE growth |
| Real textureless objects | No speckle pattern | High RMSE, poor convergence |

---

## 5. ZNSSD Similarity Criterion

### 5.1 Why ZNSSD?

The choice of image similarity criterion fundamentally affects both accuracy and robustness. This implementation uses the **Zero-mean Normalised Sum of Squared Differences (ZNSSD)**:

```
C_ZNSSD = Σ [ (f(x) - f̄) / ||f - f̄|| - (g(x') - ḡ) / ||g - ḡ|| ]²
```

where `f̄` and `ḡ` are the mean intensities of the reference and current subsets, and `||·||` denotes the L2 norm of the zero-meaned subset.

### 5.2 Illumination Invariance

ZNSSD is **invariant to linear illumination changes** of the form `g = a·f + b`:

- The zero-meaning step removes additive bias `b`
- The norm division removes multiplicative scale `a`
- Only relative texture contrast is compared

This is critical for real-world DIC where lighting conditions change between frames (ambient variation, LED flicker, shadow movement). Simpler criteria like SSD (Sum of Squared Differences) would produce spurious displacement estimates from pure illumination changes.

### 5.3 Comparison with Alternative Criteria

| Criterion | Formula | Illumination Invariant | Computational Cost |
|---|---|---|---|
| **SSD** | `Σ(f - g)²` | No | Low |
| **NCC** | `Σfg / (||f||·||g||)` | Scale only | Medium |
| **ZNSSD** | `Σ(f̃ - g̃)²` | **Yes (offset + scale)** | Medium |
| **ZNCC** | `Σf̃·g̃` | Yes | Medium |

ZNSSD and ZNCC are mathematically equivalent for the purpose of finding the optimum (they share the same minimiser), but ZNSSD gives a direct residual norm for convergence checking.

### 5.4 Numerical Implementation

The implementation computes zero-meaned normalised intensities in the ICGN iteration kernel:

```c
float f_tilde = (f_val - pcomp.f_mean) / pcomp.f_norm;  // reference (precomputed mean/norm)
float g_tilde = (g_val - s_g_mean) / s_g_norm;           // current (computed each iteration)
float r = g_tilde - f_tilde;                              // ZNSSD residual
```

**Numerical stability guards:**
- `f_norm` floored to `1e-6` in precomputation (avoids division-by-zero for uniform subsets)
- `g_norm` computed as `sqrtf(max(val, 0.01f))` — minimum value prevents divide-by-zero
- Subsets with `g_norm < 0.1` are skipped entirely (near-zero contrast in current frame)

---

## 6. Validation Framework

### 6.1 Overview and Philosophy

The validation suite tests the ICGN pipeline against **synthetic ground-truth deformations** applied to a procedurally generated speckle pattern. Using synthetic data allows exact knowledge of the displacement and strain at every pixel, enabling rigorous RMSE analysis that would be impossible with real experimental data.

**Validation philosophy:** Test the algorithm's response to each type of deformation mode independently, with parameters chosen to stay within the ICGN first-order convergence basin.

### 6.2 Synthetic Speckle Frame Generation (`gen_speckle.py`)

The reference speckle pattern is generated as a binary random dot pattern:
- Dots of random radii (3–8 px) placed at random positions
- High contrast (black dots on white background or vice versa)
- Sufficient dot density to ensure well-conditioned Hessians for all subsets
- Saved as `validation/reference_speckle.png`

The speckle pattern is designed to satisfy the DIC texture requirement: each 31×31 pixel subset must contain at least 3–5 distinct intensity transitions to produce a well-conditioned 6×6 Hessian.

### 6.3 Test Video Generation (`make_test_videos.py`)

Five test videos are generated, each 10 seconds / 100 frames, using lossless FFV1 encoding (lossy MJPEG would corrupt sub-pixel displacements):

| Test | Deformation Type | End-State Parameters | Ground Truth Key |
|---|---|---|---|
| `test_translation.avi` | Rigid body translation | tx=5.0 px, ty=-3.0 px | `tx`, `ty` per frame |
| `test_strain.avi` | Uniform biaxial strain | exx=0.03, eyy=-0.015 | `exx`, `eyy` per frame |
| `test_shear.avi` | Pure shear | exy=0.02 | `exy` per frame |
| `test_rotation.avi` | Rigid body rotation | 2.0° | `angle_deg` per frame |
| `test_sinusoidal.avi` | Spatially-varying displacement | amp=1.5 px, λ=300 px | `amplitude`, `wavelength` |

Deformations ramp **linearly from 0 to end-state** over the 100-frame duration, so frame `i` applies `t = i/99` × end-state. This tests tracking stability and temporal drift, not just static accuracy.

Ground truth is saved to `validation/ground_truth_long.json` for each frame.

Deformation functions apply inverse mapping (`cv2.remap` with `INTER_CUBIC`):

```python
# Example: uniform strain — inverse map from deformed to reference
src_x = cx + (X - cx) / (1.0 + exx)
src_y = cy + (Y - cy) / (1.0 + eyy)
frame = cv2.remap(ref, src_x, src_y, cv2.INTER_CUBIC)
```

### 6.4 Validation Methodology (`run_validation.py`)

For each test:
1. The SAM2 mask file is temporarily removed so DIC runs full-frame (unmasked)
2. `cuda_dic` is executed on the test video → `multi_channel_results.csv`
3. CSV is loaded into pandas; per-frame statistics computed
4. Ground truth for each frame is looked up from `ground_truth_long.json`
5. RMSE is computed against ground truth for the primary measurement variable
6. Results plotted as: spatial field map | GT vs measured temporal | RMSE over time

**Outlier filtering** rejects `|U| > 50` or `|EXX| > 0.2` to remove diverged subsets from statistics.

**Rotation angle estimation** from the displacement field uses the Procrustes formula:
```
θ ≈ mean(x·v − y·u) / mean(x² + y²)   [radians]
```
with sign negation to match the synthetic video rotation convention.

### 6.5 RMSE Thresholds and Accuracy Labels

```python
THRESH = {"u_rmse": 0.15, "exx_rmse": 0.020}

ACCURACY_LABELS = [
    (0.01,  "EXCELLENT  (< 0.01 px)"),
    (0.05,  "VERY GOOD  (0.01–0.05 px)"),
    (0.10,  "GOOD       (0.05–0.10 px)"),
    (0.20,  "POOR       (0.10–0.20 px)"),
    (1e9,   "UNSTABLE   (> 0.20 px)"),
]
```

### 6.6 Current Validation Results (Honest Assessment)

The following results reflect the latest `run_validation.py` output (May 2026). All five tests pass their RMSE thresholds:

| Test Case | Status | Primary Metric | RMSE Value |
|---|---|---|---|
| Translation | **PASS** | U RMSE (px) | 0.01828 |
| Uniform Strain | **PASS** | EXX RMSE | 0.00556 |
| Pure Shear | **PASS** | EXY RMSE | 0.00157 |
| Rigid Rotation | **PASS** | Angle RMSE | 0.00208 |
| Sinusoidal | **PASS** | U RMSE (px) | 0.02652 |

Thresholds: `u_rmse < 0.15 px`, `exx_rmse < 0.020`.

**What works well:**
- All five deformation modes **pass** with comfortable margin
- Shear and rotation achieve **EXCELLENT** accuracy (RMSE < 0.01)
- Sinusoidal displacement, historically the hardest test for a first-order model, now reaches **VERY GOOD** (0.027 px) — a significant improvement over earlier iterations (was ~0.12 px with lossy encoding)
- Translation RMSE of 0.018 px demonstrates solid subpixel tracking across a 5 px ramp

**What currently struggles / honest caveats:**

**Translation (0.018 px — VERY GOOD, not EXCELLENT):** The frame-averaged RMSE includes early frames where warp composition error accumulates slightly. Absolute tracking is robust but the temporal average prevents reaching the sub-0.01 px tier consistently.

**Uniform Strain (0.006 — VERY GOOD):** At full end-state (exx=0.03), the first-order shape function is a good fit, but per-frame averaging across the full ramp includes low-strain frames where numerical noise dominates the relative error.

**Sinusoidal (0.027 px):** The spatially-varying field `u(x) = A·sin(2πx/λ)` with A=1.5 px and λ=300 px creates a non-linear displacement gradient within each 31×31 subset. The first-order ICGN model cannot represent this curvature exactly — residual bias scales as `A × (subset/λ)²`. The current result is substantially better than earlier runs due to tighter reref_interval (20 frames) and lossless FFV1 encoding, but a second-order shape function would further reduce this toward the EXCELLENT threshold.


### 6.7 Subpixel Accuracy Analysis

The translation test achieves **0.018 px RMSE** at a ground truth displacement of up to 5 px — a relative error of ~0.36% of the full displacement range, well within the subpixel regime. This is enabled by:

1. **4-point Richardson gradients** in Hessian precomputation
2. **Tight convergence threshold** (1e-4 px)
3. **Lossless FFV1 encoding** in test video (eliminating JPEG block artifacts)
4. **Larger subset** (31×31 px) for better-conditioned Hessian

### 6.8 Running the Validation Suite

```bash
cd validation
python gen_speckle.py          # Generate reference_speckle.png
python make_test_videos.py     # Generate 5 test videos + ground_truth_long.json
python run_validation.py       # Run DIC + analyze + generate plots_report/
cat latest_validation_report.md
```

---

## 7. FPS Optimization Strategies

### 7.1 Summary of All Speed Optimizations

The pipeline achieves ~160–200 FPS on a V100 GPU (1024×1024, subset=31, step=10, ~10,000 ROIs) through a layered set of optimizations. Each is described below.

### 7.2 Automatic Resolution Downscaling

**Mechanism:** The `--scale=<f>` CLI argument applies `cv2::resize(INTER_AREA)` immediately after video decode, before any GPU upload:

```bash
./cuda_dic video.mp4 --scale=0.5   # Process at 50% of native resolution
```

**Effect on throughput:**
- For 4K (3840×2160) video: native processing is impractical; `--scale=0.25` reduces to 960×540, cutting pixel count by 16×
- ROI count scales as `(w·h/step²)`, so a 0.5× downscale reduces subsets by ~4×
- ICGN throughput scales approximately linearly with subset count

**Trade-off:** Subpixel accuracy degrades slightly at lower resolution because the effective spatial resolution of the displacement field is reduced by the scale factor.

### 7.3 Adaptive Cold/Warm Iteration Counts

The most impactful single optimization for FPS:

```
reref_interval = 20 frames
cold_iters = 50   (1 frame in 20 — full convergence from zero)
warm_iters = 20   (19 frames in 20 — warm-start from previous result)
```

Warm frames converge in ~5–8 actual iterations (the kernel runs 20 but `d_converged` flags early exit). This reduces average per-frame GPU time by approximately 60% compared to always using 50 iterations.

### 7.4 ROI Restriction via SAM2 Mask

Without masking, the full 1024×1024 / step=10 grid produces ~9,800 ROI centers covering the entire frame including background. When a SAM2 mask is loaded, ROIs are filtered to only those inside the specimen region — typically 2,000–5,000 centers for a mid-frame specimen.

This reduction is proportional to the specimen-to-frame area ratio. A specimen occupying 30% of the frame reduces ICGN work by ~70%.

### 7.5 Precomputed Hessians and Steepest Descent Images

The ICGN precomputation kernel (`k_precompute_icgn`) runs only once per reference frame (every 20 frames). It stores:
- `H_inv[36]` — 6×6 inverse Hessian per center (float32, 144 bytes per center)
- `f_mean`, `f_norm` — scalar stats per center
- `d_sdi_store` — `N × subset² × 6` steepest descent images

This means the per-frame iteration kernel performs **zero Hessian computation** — only the b-vector accumulation (a dot product over subset pixels) is recomputed each frame.

### 7.6 Spatial Grid IDW Interpolation (500× Speedup)

The dense strain field interpolation via IDW naively requires `O(N × W × H)` operations — for 10,000 centers and a 1024×1024 frame, this is ~10 billion distance computations per frame.

The `StrainGrid` structure (CSR-format spatial hash) solves this:
- ROI centers are bucketed into `(step×step)` cells at build time
- Each pixel searches only the `(2·CELL_HALF+1)² = 49` surrounding cells
- Each cell contains at most 1–2 centers → inner loop ≈49 iterations
- Total cost: O(W×H×49) — independent of N

```
Brute-force IDW: O(N × W × H) = O(10,000 × 1,024 × 1,024) ≈ 10B ops
Spatial-grid IDW: O(W × H × 49)                             ≈ 50M ops
Speedup: ~200–500×
```

### 7.7 Buffered CSV Export

CSV rows are written every 10 frames, not every frame:
```cpp
const int CSV_INTERVAL = 10;
if (frame_idx % CSV_INTERVAL == 0) {
    cudaMemcpy(h_params.data(), d_params, ...);  // single D→H copy
    // build string buffer, write to file
}
```

This amortises the `cudaMemcpy` (PCIe latency ~50–200 µs) and file I/O over 10 frames.

### 7.8 Mask Warping Throttling

The forward-scatter mask warp (`warp_mask_by_displacement`) runs on CPU using OpenCV and involves iterating over all mask pixels. It runs every `WARP_INTERVAL = 5` frames rather than every frame to limit CPU-side overhead.

### 7.9 Current FPS Bottlenecks

From V100 roofline analysis (`dgx_benchmark_results_20260111_062617.txt`):

```
ICGN Iteration kernel:
  Compute Intensity: 0.28 FLOPS/byte
  Achieved Bandwidth: 518.88 GB/s  (57.8% of peak 898 GB/s)
  Achieved Compute:   145 GFLOPS   (1.9% of peak 7834 GFLOPS)
  Bound: MEMORY
```

The kernel is **memory-bandwidth bound** — the irregular texture reads for each warped subset pixel cannot be coalesced. Remaining bottlenecks:

| Bottleneck | Cost | Location |
|---|---|---|
| Video decode | ~2–5 ms/frame | CPU (OpenCV) |
| CPU→GPU memcpy | ~0.5–1 ms | PCIe |
| ICGN iteration (warm) | ~0.18 ms | GPU |
| Mask warp (every 5f) | ~10–30 ms | CPU (OpenCV remap) |
| Strain IDW interpolation | ~0.5 ms | GPU |
| Visualization render | ~5–15 ms | CPU (OpenCV imshow) |

The mask warp (CPU forward-scatter) is the largest variable-cost operation; disabling visualization (`cv::imshow`) is the single biggest FPS unlock for headless use.

---

## 8. Multi-Object DIC via SAM2 Segmentation

### 8.1 Workflow Overview

```
[Offline: sam2_roi_extractor_v2.py]
  User provides video path
  Clicks one or more points on objects of interest in first frame
  SAM2 generates binary masks for each object
  Masks encoded as single multi-channel PNG:
    Pixel value 10 → Channel 0 (Object A)
    Pixel value 20 → Channel 1 (Object B)
    Pixel value 30 → Channel 2 (Object C)
    ...
  Output: rois_mask.png

[Runtime: main.cpp]
  Load rois_mask.png → SAM2_ROI_Loader
  Generate full grid of ROI centers
  filter_rois_by_mask(): keep only centers inside mask
  Each center tagged with channel ID (pixel_val/10 - 1)
  ICGN runs only on masked centers
  CSV export includes RegionID column per measurement
  Visualization: color-coded dots by channel ID
```

### 8.2 Mask Channel Encoding

The `filter_rois_by_mask` function decodes object membership from pixel intensity:

```cpp
int channel_id = (pixel_val / 10) - 1;
// pixel=10 → ch0, pixel=20 → ch1, pixel=30 → ch2, ...
```

This encoding allows up to 25 objects (pixel values 10, 20, ..., 250) in a single grayscale PNG. Each object's measurement points are independently labelled in the CSV with `RegionID`.

### 8.3 Dynamic Mask Warping

The mask warped every 5 frames to follow the specimen as it deforms:

```
total_displacement = cumulative_displacement + current_incremental_displacement
forward_scatter_warp(original_mask, total_displacement) → warped_mask
morphological_closing(warped_mask, 7×7 kernel)  # fill scatter gaps
filter_rois_by_mask(full_grid, warped_mask) → updated active centers
```

**Why forward-scatter:** The DIC displacement tells where reference-frame pixels *went* in the current frame — so we scatter original mask pixels to their current positions.

**Why morphological closing:** Forward scattering is not bijective — multiple source pixels can land on the same target, leaving gaps. A 7×7 closing kernel fills gaps up to 3 pixels wide, sufficient for step=10 grids.

**Why `d_u_cumulative` (not `d_u`):** After re-referencing, `d_u`/`d_v` reset to zero (they track motion relative to the current reference frame). The mask must track objects from frame 0, so the total displacement = cumulative (frame 0→current_ref) + incremental (current_ref→current_frame) is used.

### 8.4 Advantages of Segmentation-Guided DIC

| Advantage | Mechanism |
|---|---|
| **Faster computation** | Fewer active subsets → less ICGN work per frame |
| **Focused tracking** | Measurements concentrated where deformation occurs |
| **Reduced background noise** | Static background subsets excluded from CSV |
| **Multi-object analysis** | Independent strain fields per object, tagged by RegionID |
| **Interpretable visualization** | Color-coded channel dots overlay on live video |

### 8.5 Disadvantages and Known Problems

| Limitation | Technical Cause | Observed Behaviour |
|---|---|---|
| **Mask instability** | First-frame-only SAM2 segmentation; no temporal re-segmentation | Mask drifts from object boundaries over time |
| **Flickering** | Large deformations cause forward-scatter holes; morphological closing is approximate | Mask boundary oscillates frame to frame |
| **Temporal inconsistency** | ROI count changes trigger precomputation resets (`is_cold_frame=true`) | Brief FPS dip + accuracy degradation every ROI update |
| **Texture dependency** | DIC displacement used for mask warping; if DIC fails, mask fails | Mask collapses on textureless objects |

### 8.6 Why the SAM2 Video Predictor API Was NOT Used

SAM2 provides a `VideoPredictor` API that propagates masks temporally across all video frames with learned temporal consistency. This was explicitly **not used** for the following reasons:

1. **Real-time constraint:** SAM2 VideoPredictor requires processing all frames before playback — incompatible with live/streaming video. Per-frame mask prediction latency is ~50–200 ms on a GPU, far exceeding the target 5 ms/frame budget.

2. **GPU memory conflict:** SAM2 requires several GB of VRAM for its ViT backbone. Running SAM2 VideoPredictor concurrently with the ICGN solver would exhaust GPU memory on mid-range cards (8–16 GB).

3. **Computational cost:** The SAM2 encoder processes entire video frames at full resolution. DIC has no need for semantic understanding — it only needs a binary foreground mask, which a simpler first-frame segmentation provides adequately.

4. **DIC precision concerns:** Frame-to-frame mask updates from SAM2 would cause the active ROI set to change on every frame, continuously triggering cold-frame ICGN precomputation — destroying the warm-start FPS advantage.

5. **Complexity:** Integrating a full SAM2 video inference server into the C++/CUDA pipeline would require inter-process communication, synchronisation overhead, and a Python subprocess — significantly increasing system complexity for marginal gain.

The current approach (single SAM2 segmentation of frame 0 + DIC-driven mask warping) is simpler, faster, and sufficient for well-textured specimens under moderate deformation.

### 8.7 Why YOLO Tracking Was Not Used

YOLO-based object detection + tracking (e.g., ByteTrack, SORT) was not used because:
- YOLO provides bounding boxes, not pixel-precise masks — ROI filtering requires a per-pixel mask
- YOLO tracking adds ~10–30 ms per frame latency (incompatible with DIC real-time budget)
- Object class labels are irrelevant to DIC — only the mask boundary matters
- For the DIC use case (controlled lab specimens), a one-time SAM2 click-segmentation is more accurate than YOLO detection

---

## 9. GUI and Visualization

### 9.1 Interface Layout

The visualization window `"Multi-Channel DIC Strain"` displays a composite overlay:

```
┌────────────────────────────────────────────────────────┐
│  Type: exx | Range: [-0.0023, 0.0051]                  │  ← Status bar(white text)
│  Press D to toggle dots, 1-3 for strain type           │
│                                                        │
│   ┌──────────────────────────────────────────────┐     │
│   │                                              │     │
│   │   Original frame (60% opacity)               │     │
│   │   + JET heatmap (40% opacity, masked)        │     │
│   │   + Channel-colored ROI dots (optional)      │     │
│   │                                              │     │
│   └──────────────────────────────────────────────┘     │
└────────────────────────────────────────────────────────┘
```

### 9.2 Visualization Rendering Pipeline

For each frame:

```cpp
// 1. Copy active strain channel from GPU
cudaMemcpy2D(h_strain.data(), w*sizeof(float), d_strain, pitchBytesF, ...);

// 2. Compute dynamic range within mask
cv::minMaxLoc(strain_mat, &min_strain, &max_strain, NULL, NULL, mask_u8 > 0);

// 3. Normalise to 8-bit
strain_mat.convertTo(strain_vis_8u, CV_8U, 255/(max-min), -min*255/(max-min));

// 4. Apply JET colormap
cv::applyColorMap(strain_vis_8u, colored_strain, cv::COLORMAP_JET);

// 5. Alpha-blend with original frame
cv::addWeighted(frame, 0.6, colored_strain, 0.4, 0, heatmap_part);

// 6. Copy heatmap only into masked region
heatmap_part.copyTo(overlay, mask_u8 > 0);
```

### 9.3 Heatmap Details

- **Colormap:** JET (blue = minimum, red = maximum strain)
- **Dynamic range:** Auto-scaled per frame within the mask area — adapts to growing strain
- **Minimum range guard:** If `|max − min| < 1e-5`, range is clamped to `[-0.005, 0.005]` to prevent all-black display on zero-strain frames

### 9.4 Channel Dot Visualization

When enabled (`show_dots = true`), ROI centers are rendered as 1-pixel colored circles color-coded by `RegionID`:

| Channel | Color |
|---|---|
| 0 | Red |
| 1 | Green |
| 2 | Blue |
| 3 | Yellow |
| 4 | Magenta |
| 5 | Cyan |
| 6 | Purple |
| 7 | Orange |

### 9.5 Keyboard Controls

| Key | Action |
|---|---|
| `1` | Display εxx (horizontal normal strain) |
| `2` | Display εyy (vertical normal strain) |
| `3` | Display εxy (engineering shear strain) |
| `d` / `D` | Toggle ROI channel dot overlay |
| `q` / `Q` / `ESC` | Quit application |

### 9.6 Output Files

| File | Format | Content |
|---|---|---|
| `multi_channel_results.csv` | CSV | Frame, RegionID, ROI_ID, X, Y, U, V, EXX, EYY, EXY |
| `rois_mask.png` | Grayscale PNG | Multi-channel SAM2 mask (pixel encoding) |
| `validation/plots_report/*.png` | PNG | Validation spatial+temporal+RMSE plots |
| `validation/latest_validation_report.md` | Markdown | PASS/FAIL summary table |

---

## 10. Current Limitations

### 10.A Synthetic-Only Validation

**The pipeline has been validated exclusively on synthetic speckle-pattern frames.** Real-world experiments introduce challenges not present in synthetic data:

- **Natural surfaces lack speckle patterns:** Painted specimens, rubber, metal, and bone surfaces do not have the high-frequency random intensity variation that DIC requires. The ICGN Hessian becomes near-singular, causing divergence or no-update graceful skips.
- **JPEG/video compression artifacts:** Real camera outputs (H.264, H.265, even MJPEG) introduce block artifacts that are correlated between frames — creating false displacement signals at block boundaries.
- **Lens distortion:** Real optics introduce barrel or pincushion distortion not accounted for by the affine shape function.
- **Out-of-plane motion:** Real specimens may tilt or rotate in 3D, causing apparent in-plane strain that is not real deformation.
- **Non-uniform illumination:** Shadows, specular reflections, and LED flicker produce local intensity changes that ZNSSD only partially compensates.

### 10.B Mask Does Not Properly Follow Moving/Deforming Objects

This is the most significant practical limitation of the current system. The mask warping approach fails or degrades under the following conditions:

**Structural causes:**
1. **First-frame-only segmentation:** SAM2 runs only once on frame 0. The mask has no mechanism to re-segment the object in later frames if it deforms significantly. The mask shape is fixed at frame-0 appearance.

2. **No temporal mask propagation:** SAM2's temporal tracking capability (VideoPredictor) is not used. Without it, the mask boundary does not adapt to changing object shape — it merely translates/warps rigidly.

3. **Forward-scatter is not bijective:** When multiple reference-frame pixels map to the same target position, gaps appear in the warped mask. Morphological closing fills most gaps, but large or fast-moving regions can develop persistent holes.

4. **Cumulative warping errors:** Each re-referencing event composes warp errors. After 100+ reref events, the cumulative displacement field used for mask warping carries accumulated quantisation and interpolation error.

**Motion-induced causes:**
5. **Large displacement between frames:** If the object moves faster than 1–2 pixels/frame between the DIC processing resolution and the mask update interval (every 5 frames), the forward-scatter warp leaves the mask behind.

6. **Rotation and large deformation:** The DIC displacement field is computed on a sparse grid (step=10 px). For large rigid rotations (>5°), the linear interpolation between grid points introduces mask warping errors — the mask boundary becomes jagged or distorted.

7. **Motion blur:** Fast-moving objects cause blurred frame content. Both DIC (poor correlation) and SAM2 (incorrect first-frame mask if blur is present at t=0) fail in this regime.

8. **Illumination variation:** ZNSSD compensates global illumination changes but not local ones. Local shadows on the object cause regional DIC failure, which then propagates incorrect displacement vectors into the mask warp.

9. **Texture inconsistency:** If the object surface has weak or repetitive texture (e.g., a smooth metal rod, a uniform fabric), subsets decorrelate between frames. The mask warp relies on DIC accuracy — if DIC fails, the mask cannot follow the object.

**Mask state dependency:**
10. **2% ROI change threshold:** The mask update only triggers a precomputation reset if the active ROI count changes by more than 2%. Small-but-consistent mask drift may not exceed this threshold, causing the active ROI set to slowly diverge from the actual object location without triggering a correction.

### 10.C Large Deformation Causes Mask Disintegration

Under large deformations (strain > 5%, displacement > 20 px), the mask progressively deteriorates:

**Flickering:** The forward-scatter warp places mask pixels at integer-rounded positions. Frame-to-frame, the rounding direction flips for pixels near 0.5 px boundaries, causing individual pixels to appear and disappear — perceived as mask boundary flickering.

**Holes:** Regions of the mask where the local density of DIC measurement points is low (near boundaries, near singular subsets) produce sparse displacement estimates. The forward-scatter warp leaves these regions unmapped, creating holes that morphological closing cannot fully repair.

**Boundary instability:** At the specimen boundary, subsets straddle the foreground/background boundary. These subsets mix material (deforming) and background (static) pixels, producing erroneous displacement estimates at the boundary. The mask warp then receives corrupted displacements at the edges, causing the boundary to distort.

**Technically:** Forward-scatter is an inherently ill-posed operation for producing dense output from sparse input. The problem worsens as deformation magnitude increases, because the displacement field divergence (∇·u) increases and the Jacobian of the warp approaches zero (topological folding).

---

## 11. Future Improvements

### 11.1 Temporal Mask Propagation

Implement adaptive re-segmentation triggered by IoU drift detection. The `verify_mask_by_displacement` function already computes IoU between the current mask and the DIC-warped expected mask. When IoU drops below 0.85, trigger a SAM2 re-segmentation of the current frame via subprocess call. This would restore mask fidelity after large deformations without requiring the full VideoPredictor API.

### 11.2 Optical Flow–Assisted Mask Tracking

Replace the DIC-displacement-based mask warp with Lucas-Kanade optical flow (OpenCV `cv2.calcOpticalFlowPyrLK`) computed on a coarse grid. Optical flow is more robust to textureless regions than ICGN DIC and runs in 5–10 ms per frame on CPU. Use optical flow to warp the mask, and DIC for the accurate strain measurement — separating the two concerns.

### 11.3 Inverse Warping for Mask Propagation

Replace forward-scatter mask warping with inverse warping (`cv2.remap`): for each pixel in the current frame, look up where it came from in the reference frame using the inverse DIC field. This eliminates forward-scatter holes by construction. The displacement field interpolation already supports this via `interpolate_displacement_dense`.

### 11.4 CUDA Acceleration of Mask Warping

The current mask warping runs on CPU (~10–30 ms/frame). A CUDA kernel implementing inverse warp + nearest-neighbour resampling would reduce this to <0.5 ms, removing the dominant CPU-side bottleneck.

### 11.5 Second-Order Deformation Model

The first-order shape function (6 parameters) fails for sinusoidal and highly nonlinear displacement fields. A second-order model adds 6 more parameters (Δuₓₓ, Δuₓᵧ, Δu_yy, Δvₓₓ, Δvₓᵧ, Δv_yy), requiring a 12×12 Hessian. The GPU architecture is well-suited to this — the precomputation kernel simply needs additional gradient terms.

### 11.6 Adaptive Remasking on ROI Drift

Instead of relying solely on the 2% ROI count threshold, implement a per-ROI drift detector: if the ZNSSD residual of a converged ROI exceeds a threshold (indicating it has slipped to a different texture region), flag it for re-initialisation from the current mask. This would handle gradual mask creep without triggering full cold-frame recomputation.

### 11.7 Real-World Dataset Validation

The next critical validation step is testing on canonical DIC benchmark datasets:
- **SEM DIC Challenge** (Sandia National Laboratories): well-characterised specimens with known deformation
- **DIC Challenge 2.0 datasets**: standardised test cases for inter-laboratory comparison
- **In-house speckle-painted specimens** under uniaxial tension with load cell ground truth

### 11.8 Better Subpixel Interpolation

Replace the current `cubicInterpolate2D` (which normalises cubic weights) with a proper bicubic interpolation using the Hermite kernel without normalisation. The current implementation divides by `weight_sum` to avoid ringing, but this slightly biases the estimate. A true Keys bicubic would improve sub-0.01 px accuracy.

### 11.9 Multi-GPU Support

The current implementation uses a single CUDA stream and a single GPU. For very high ROI counts, partitioning the center list across multiple GPUs (with each GPU owning a spatial partition) would provide near-linear scaling. NCCL or peer-to-peer transfers would be needed only for the border region overlap.

---

## 12. Repository Structure

```
Internship/
│
├── src/
│   ├── main.cpp                    # Main pipeline orchestrator
│   ├── dic_kernels.cu              # All CUDA kernels (ICGN, interpolation, scatter)
│   ├── strain_kernels.cu           # Finite-difference strain computation kernel
│   ├── sam2_roi_loader_v2.hpp      # C++ SAM2 mask loader + ROI filtering + mask warping
│   ├── sam2_roi_extractor_v2.py    # Offline SAM2 segmentation script (Python)
│   ├── sam2_roi_loader.hpp         # (Legacy v1 loader — superseded by v2)
│   ├── sam2_roi_extractor.py       # (Legacy v1 extractor — superseded by v2)
│   └── deepdic_stub.cpp            # Stub for future TensorRT-based DIC inference
│
├── include/
│   ├── dic_kernels.hpp             # CUDA kernel declarations + data structures
│   └── deepdic.hpp                 # DeepDIC stub interface
│
├── validation/
│   ├── gen_speckle.py              # Generate reference_speckle.png
│   ├── make_test_videos.py         # Generate 5 synthetic test videos + ground truth JSON
│   ├── run_validation.py           # Run DIC on all test videos + RMSE analysis + plots
│   ├── analyze_csv.py              # Standalone CSV analysis utility
│   ├── reference_speckle.png       # Synthetic speckle pattern (generated)
│   ├── ground_truth_long.json      # Frame-by-frame ground truth for all test cases
│   ├── validation_results.json     # Last validation run results
│   ├── latest_validation_report.md # Auto-generated PASS/FAIL summary
│   ├── plots_report/               # Per-test validation plots (PNG)
│   └── test_*.avi                  # Synthetic test videos (generated)
│
├── build/                          # CMake build directory (generated)
│   └── cuda_dic                    # Compiled binary
│
├── CMakeLists.txt                  # CMake build configuration
├── README.md                       # This document
├── RUNNING_INSTRUCTIONS.md         # Quick-start guide
├── rois_mask.png                   # SAM2-generated mask (optional, user-provided)
├── multi_channel_results.csv       # DIC output (generated during runtime)
└── dgx_benchmark_results_*.txt     # V100 roofline benchmark results
```

**Key data structures** (defined in `dic_kernels.hpp`):

| Struct | Fields | Purpose |
|---|---|---|
| `ICGNParams` | `u, v, ux, uy, vx, vy` | Per-subset warp parameters (6 floats) |
| `ICGNPrecomp` | `H_inv[36], f_mean, f_norm` | Precomputed Hessian inverse + stats |
| `StrainGrid` | `d_cell_start, d_cell_indices, grid_w/h, step` | CSR spatial grid for IDW interpolation |

---

## 13. Installation and Usage

### 13.1 Prerequisites

| Dependency | Version | Purpose |
|---|---|---|
| NVIDIA GPU | Compute capability ≥ 7.0 (Volta+) | CUDA execution |
| CUDA Toolkit | ≥ 11.0 | `nvcc`, `cudart`, texture APIs |
| OpenCV | ≥ 4.2 | Video I/O, visualization, mask operations |
| CMake | ≥ 3.18 | Build system |
| GCC/G++ | ≥ 7.0 | C++17 compilation |
| Python 3 | ≥ 3.8 | SAM2 extractor, validation scripts |
| PyTorch + SAM2 | Latest | Offline mask generation only |
| NumPy, Pandas, OpenCV-Python | Any recent | Validation analysis |

**GPU Memory Requirements:**
- Minimum: ~4 GB (1080p, step=10, ~20K ROIs)
- Recommended: ≥ 8 GB (4K with downscaling, concurrent visualization)

### 13.2 Build Instructions

```bash
git clone <repo-url>
cd Internship
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
# Binary: build/cuda_dic
```

**Optional: specify GPU architecture manually:**
```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
# 86 = RTX 30xx (Ampere), 70 = V100 (Volta), 75 = RTX 20xx (Turing)
```

### 13.3 Running the Pipeline

**Step 1: Generate SAM2 mask (optional but recommended)**
```bash
cd src
python sam2_roi_extractor_v2.py --video /path/to/video.mp4
# Click on objects in the displayed window
# Mask saved to ../rois_mask.png
```

**Step 2: Run DIC**
```bash
cd build

# Basic (full resolution, mask auto-detected if rois_mask.png exists)
./cuda_dic /path/to/video.mp4

# With 50% downscaling (for 4K or performance-critical use)
./cuda_dic /path/to/video.mp4 --scale=0.5

# Webcam (live capture)
./cuda_dic 0

# Headless (no display, maximum FPS)
DISPLAY="" ./cuda_dic /path/to/video.mp4
```

**Step 3: Analyze results**
```bash
python validation/analyze_csv.py  # reads multi_channel_results.csv
```

### 13.4 Running the Validation Suite

```bash
cd validation

# 1. Generate reference speckle pattern
python gen_speckle.py

# 2. Generate synthetic test videos + ground truth
python make_test_videos.py

# 3. Run validation (auto-runs cuda_dic + analyzes output)
python run_validation.py

# 4. View results
cat latest_validation_report.md
ls plots_report/
```

### 13.5 Runtime Parameters

| Parameter | CLI / Code | Default | Effect |
|---|---|---|---|
| Video path | `./cuda_dic <path>` | Hardcoded default | Input video or `"0"` for webcam |
| Downscale factor | `--scale=<f>` | 1.0 (native) | Processing resolution multiplier |
| Subset size | `const int subset = 31` (main.cpp:112) | 31 | ICGN window size in pixels |
| Step size | `const int step = 10` (main.cpp:113) | 10 | ROI grid spacing |
| Cold iterations | `const int cold_iters = 50` | 50 | ICGN iters on first/post-reref frames |
| Warm iterations | `const int warm_iters = 20` | 20 | ICGN iters on warm frames |
| Convergence threshold | `float conv_threshold = 1e-4f` | 1×10⁻⁴ | Per-subset convergence criterion |
| Re-ref interval | `const int reref_interval = 20` | 20 | Frames between reference swaps |
| Mask warp interval | `const int WARP_INTERVAL = 5` | 5 | Frames between mask updates |
| CSV export interval | `const int CSV_INTERVAL = 10` | 10 | Frames between CSV writes |

### 13.6 Output CSV Format

`multi_channel_results.csv` columns:

| Column | Type | Description |
|---|---|---|
| `Frame` | int | Video frame index (1-based) |
| `RegionID` | int | SAM2 channel ID (-1 if no mask) |
| `ROI_ID` | int | Index within active center list |
| `X`, `Y` | int | Center pixel coordinates |
| `U`, `V` | float | Cumulative displacement (pixels) |
| `EXX` | float | Horizontal normal strain `∂u/∂x` |
| `EYY` | float | Vertical normal strain `∂v/∂y` |
| `EXY` | float | Engineering shear strain `½(∂u/∂y + ∂v/∂x)` |

---

## 14. Results and Validation Outputs

### 14.1 Validation Plot Outputs

After running `run_validation.py`, the following plots are generated in `validation/plots_report/`:

| File | Content |
|---|---|
| `translation_report.png` | Spatial U field \| GT vs measured Tx \| U RMSE over time |
| `strain_report.png` | Spatial EXX field \| GT vs measured EXX \| EXX RMSE over time |
| `shear_report.png` | Spatial EXY field \| GT vs measured EXY \| EXY RMSE over time |
| `rotation_report.png` | Spatial EXX field \| GT angle vs estimated angle \| RMSE |
| `sinusoidal_report.png` | Spatial EXY field \| GT amp vs estimated \| U RMSE |

*[Placeholder: embed plots here after running validation suite]*

```
![Translation Validation](validation/plots_report/translation_report.png)
![Strain Validation](validation/plots_report/strain_report.png)
![Shear Validation](validation/plots_report/shear_report.png)
![Rotation Validation](validation/plots_report/rotation_report.png)
![Sinusoidal Validation](validation/plots_report/sinusoidal_report.png)
```

### 14.2 Performance Benchmark (V100 DGX)

From `dgx_benchmark_results_20260111_062617.txt`:

```
Video: 1024×1024, subset=31, step=10
GPU:   Tesla V100-DGXS-32GB (SM80, 1.53 GHz)

ICGN Iteration kernel:
  Time per call:    0.177 ms
  Bandwidth:        518.88 GB/s  (57.8% of 898 GB/s peak)
  Compute:          145.23 GFLOPS (1.9% of 7834 GFLOPS peak)
  Bound:            MEMORY

Average FPS: 159–199 FPS
Frame time:  5.3–6.3 ms
```

### 14.3 Multi-Object Tracking Output

*[Placeholder: screenshot of GUI showing multi-channel DIC with color-coded channel dots and strain heatmap overlay]*

---

## 15. Engineering Design Decisions

### 15.1 Why First-Order (Affine) Deformation Model?

**Decision:** Use a 6-parameter first-order shape function rather than a 12-parameter second-order model.

**Rationale:**
- First-order is sufficient for most experimental mechanics scenarios (strain < 5%, smooth deformation fields)
- The 6×6 Hessian inverts deterministically in O(36) operations; the 12×12 case requires significantly more work and storage
- Each `ICGNPrecomp` stores 36 floats for `H_inv`; doubling to 144 floats would increase precomp memory by 4× (from ~1.4 MB to ~5.7 MB for 10K centers)
- The SDI storage (`N × subset² × 6`) would double to `N × subset² × 12` — pushing against shared memory limits
- First-order is the standard in published DIC literature and allows direct comparison with other implementations

**Trade-off accepted:** Sinusoidal and higher-order deformation fields are less accurately tracked (U RMSE ~0.027 px vs ~0.002–0.006 for purely linear deformations). A second-order model would reduce sinusoidal error further toward the EXCELLENT threshold.

### 15.2 Why Local DIC Instead of Global DIC?

**Decision:** Independent per-subset ICGN rather than a global finite-element DIC formulation.

**Rationale:**
- Local DIC is **embarrassingly parallel** — each subset is completely independent, making it ideal for GPU execution with one thread block per subset
- No mesh generation or global system assembly required
- No matrix sparsity patterns to manage on GPU
- Handles discontinuous deformation fields (crack propagation, sliding interfaces) naturally — global DIC requires special discontinuity elements
- The DIC literature shows that local ICGN achieves comparable accuracy to global methods for continuous deformation fields

**Trade-off accepted:** No spatial regularisation — noisy subsets produce isolated outlier measurements not smoothed by neighbouring constraints.

### 15.3 Why SAM2 for Segmentation?

**Decision:** Use SAM2 (Meta AI, 2024) for first-frame object segmentation rather than classical thresholding, Canny edge detection, or GrabCut.

**Rationale:**
- SAM2 handles arbitrary object shapes, complex boundaries, and partially occluded objects from a single point click — no tuning required
- Produces pixel-precise masks suitable for per-pixel ROI filtering
- State-of-the-art zero-shot performance on unseen objects
- The one-time offline cost (~1–5 seconds) is acceptable for the real-time pipeline

**Trade-off accepted:** Requires a Python environment with PyTorch and SAM2 weights (~2.4 GB). The C++ runtime has no SAM2 dependency — only the pre-generated `rois_mask.png` file.

### 15.4 Why ZNSSD as the Similarity Criterion?

**Decision:** Use ZNSSD rather than SSD, NCC, or ZNCC.

**Rationale:**
- ZNSSD is invariant to both additive (brightness) and multiplicative (contrast) illumination changes — essential for real video with non-controlled lighting
- Mathematically equivalent to ZNCC for optimisation purposes (same gradient, same Hessian) but directly interpretable as a normalised residual
- Converges in the same number of iterations as NCC-based ICGN (identical Hessian structure)
- Widely validated in experimental DIC literature (Pan 2010, Blaber 2015)

### 15.5 Why Incremental Tracking with Re-Referencing?

**Decision:** Use periodic re-referencing (every 20 frames) rather than tracking relative to a fixed frame 0.

**Rationale:**
- Fixed-reference DIC accumulates bias as the image texture deforms — the reference subset becomes increasingly mismatched with the current frame texture
- Re-referencing keeps the incremental displacement small (staying within the ICGN convergence basin)
- Warm-start ICGN after re-referencing converges in ~5–8 iterations rather than 50
- Cumulative displacement is preserved via warp composition — measurement accuracy is not compromised

**Trade-off accepted:** Warp composition introduces small numerical errors that accumulate over many re-referencing events. The `compose_params` function implements exact 3×3 matrix composition to minimise this error.

### 15.6 Why Synthetic Validation First?

**Decision:** Validate exclusively on synthetic speckle-pattern data before attempting real-world validation.

**Rationale:**
- Synthetic data provides **exact** ground truth at every pixel — real experiments require load-cell measurements, LVDT, or stereo DIC cross-reference
- Synthetic tests isolate individual deformation modes — real experiments have coupled effects (translation + strain + out-of-plane simultaneously)
- Lossless FFV1 video encoding eliminates compression artifacts — real cameras introduce lossy artifacts that add noise to the validation signal
- Synthetic validation catches algorithmic bugs (wrong strain formula, incorrect warp composition) before they are obscured by real-world noise
- This is standard practice in DIC software development (see SEM DIC Challenge methodology)

**Trade-off accepted:** Synthetic validation overstates real-world performance — especially for textureless objects, compression artifacts, and illumination variation.

---

## References

1. **Baker & Matthews (2004):** *Lucas-Kanade 20 Years On: A Unifying Framework* — foundational ICGN derivation
2. **Pan et al. (2009):** *Two-dimensional digital image correlation for in-plane displacement and strain measurement: a review* — DIC methodology survey
3. **Pan (2010):** *Full-field strain measurement using a two-dimensional Savitzky-Golay digital differentiator in digital image correlation* — strain computation methods
4. **Blaber et al. (2015):** *Ncorr: Open-Source 2D Digital Image Correlation Matlab Software* — reference implementation
5. **Keys (1989):** *Cubic convolution interpolation for digital image processing* — Catmull-Rom kernel derivation
6. **Riyami et al. (2024):** *SAM 2: Segment Anything in Images and Videos* — SAM2 model description

---

*Generated: May 2026 | Internship Research Project*
*GPU: NVIDIA Tesla V100-DGXS-32GB | CUDA 11+ | OpenCV 4.x*
