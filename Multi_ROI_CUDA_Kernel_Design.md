# Multi-ROI CUDA Kernel Design for Digital Image Correlation (DIC)

## Overview

This document describes the design and implementation of a CUDA kernel optimized for processing multiple Regions of Interest (ROIs) in a single GPU kernel launch for Digital Image Correlation (DIC) applications. The kernel implements the Inverse Compositional Gauss-Newton (ICGN) algorithm with a block-per-ROI strategy, enabling efficient parallel processing of hundreds of ROIs simultaneously.

## Design Goals

- **High Throughput**: Process hundreds of ROIs in a single kernel launch
- **Memory Efficiency**: Minimize global memory accesses through shared memory caching
- **Warp-Level Parallelism**: Utilize CUDA warp intrinsics for efficient reductions
- **Scalability**: Support variable ROI sizes and counts limited only by GPU occupancy

## Architecture

### Kernel Launch Configuration

```cpp
// One block per ROI, one warp (32 threads) per block
dim3 grid(N_ROI);        // e.g., 64, 128, 256, 512 blocks
dim3 block(32);          // Exactly one warp per block
size_t shared_bytes = subset_size * subset_size * sizeof(float);
k_icgn_multi_roi<<<grid, block, shared_bytes>>>(...);
```

### ROI Descriptor Structure

```cpp
struct ROI {
    int cx, cy;        // Center pixel coordinates
    int half_w;        // Half-width of ROI (e.g., 64 pixels → 129×129 window)
    float u0, v0;      // Initial displacement guess
};
```

### Memory Layout

- **Global Memory**: Input textures (reference and current images), ROI array, output displacement array
- **Shared Memory**: Reference subset patch cache (per block)
- **Registers**: Per-thread accumulators for Hessian matrix and gradient vector

## Algorithm Flow

### 1. Reference Patch Loading

Each block loads its ROI's reference subset into shared memory:

```cpp
// Cooperative loading across 32 threads
for (int i = tid; i < area; i += 32) {
    int px = i % win, py = i / win;
    int x = roi.cx - half_w + px;
    int y = roi.cy - half_w + py;
    if (x >= 0 && x < w && y >= 0 && y < h) {
        s_ref[i] = tex2D<float>(texRef, x + 0.5f, y + 0.5f);
    } else {
        s_ref[i] = 0.0f;  // Boundary handling
    }
}
__syncthreads();
```

### 2. ICGN Iteration Loop

For each Newton iteration:

#### a) Residual and Gradient Computation

Each thread processes a subset of pixels:

```cpp
for (int i = tid; i < area; i += 32) {
    // Compute pixel coordinates
    int px = i % win, py = i / win;
    int xc = roi.cx - half_w + px;
    int yc = roi.cy - half_w + py;

    // Boundary check
    if (xc < 1 || xc >= w-1 || yc < 1 || yc >= h-1) continue;

    // Sample reference from shared memory
    float ref_val = s_ref[i];

    // Sample current image with current displacement
    float cur_val = tex2D<float>(texCur, xc + u + 0.5f, yc + v + 0.5f);

    // Temporal difference
    float it = cur_val - ref_val;

    // Spatial gradients (central differences on reference)
    float ref_xp = tex2D<float>(texRef, xc + 1 + 0.5f, yc + 0.5f);
    float ref_xm = tex2D<float>(texRef, xc - 1 + 0.5f, yc + 0.5f);
    float ref_yp = tex2D<float>(texRef, xc + 0.5f, yc + 1 + 0.5f);
    float ref_ym = tex2D<float>(texRef, xc + 0.5f, yc - 1 + 0.5f);

    float ix = 0.5f * (ref_xp - ref_xm);
    float iy = 0.5f * (ref_yp - ref_ym);

    // Accumulate Hessian and gradient
    Axx += ix * ix;
    Axy += ix * iy;
    Ayy += iy * iy;
    bx += ix * it;
    by += iy * it;
}
```

#### b) Warp-Level Reduction

Reduce accumulated values across the 32-thread warp:

```cpp
// Warp reduction using shuffle intrinsics
float rAxx = warpReduceSum32(Axx);
float rAxy = warpReduceSum32(Axy);
float rAyy = warpReduceSum32(Ayy);
float rbx  = warpReduceSum32(bx);
float rby  = warpReduceSum32(by);
```

#### c) Linear System Solution

Thread 0 (lane 0) solves the 2×2 system:

```cpp
if ((tid & 31) == 0) {
    float det = rAxx * rAyy - rAxy * rAxy;
    if (fabsf(det) > 1e-8f) {
        du = ( rAyy * rbx - rAxy * rby) / det;
        dv = (-rAxy * rbx + rAxx * rby) / det;
    }
    u += du;
    v += dv;
}
```

#### d) Broadcast Updated Displacements

Broadcast the updated displacements to all threads in the warp:

```cpp
u = __shfl_sync(0xffffffff, u, 0);
v = __shfl_sync(0xffffffff, v, 0);
```

### 3. Output

After convergence, thread 0 writes the final displacement:

```cpp
if (tid == 0) {
    uv_out[roi_idx] = make_float2(u, v);
}
```

## Performance Characteristics

### Occupancy and Throughput

- **Max ROIs per Launch**: Limited by GPU's maximum grid size (typically 2^31-1) and available blocks
- **Shared Memory Usage**: ~1.76 KB per block for 21×21 subset (subset² × 4 bytes)
- **Register Pressure**: Low, as accumulators are reused across iterations
- **Memory Bandwidth**: Reduced through texture caching and shared memory for reference patches

### Scalability

- **ROI Count**: Scales linearly with GPU's block capacity
- **ROI Size**: Shared memory scales quadratically with subset size
- **Iteration Count**: Linear scaling with convergence iterations

## Usage Example

```cpp
// Host-side setup
std::vector<ROI> h_rois(N_ROI);
// ... populate h_rois ...

ROI* d_rois;
cudaMalloc(&d_rois, sizeof(ROI) * N_ROI);
cudaMemcpy(d_rois, h_rois.data(), sizeof(ROI) * N_ROI, cudaMemcpyHostToDevice);

float2* d_uv_out;
cudaMalloc(&d_uv_out, sizeof(float2) * N_ROI);

// Kernel launch
run_icgn_multi_roi(d_ref_u8, d_cur_u8, w, h, pitchBytes,
                   d_rois, N_ROI, d_uv_out, max_iters, subset_size);

// Retrieve results
std::vector<float2> h_uv(N_ROI);
cudaMemcpy(h_uv.data(), d_uv_out, sizeof(float2) * N_ROI, cudaMemcpyDeviceToHost);
```

## Advantages

1. **Parallel Efficiency**: Each ROI processed independently with minimal synchronization
2. **Memory Coherence**: Shared memory caching reduces global memory traffic
3. **Warp Utilization**: Full 32-thread warp cooperation for reductions
4. **Scalability**: Easy to scale from dozens to thousands of ROIs
5. **Load Balancing**: Natural load balancing when ROI sizes are similar

## Comparison with Original `run_icgn` Kernel

The multi-ROI kernel (`k_icgn_multi_roi`) represents a fundamental redesign compared to the original `run_icgn` implementation, optimized for different use cases:

### Architecture Differences

| Aspect | `run_icgn` (Original) | `k_icgn_multi_roi` (Multi-ROI) |
|--------|----------------------|-------------------------------|
| **Processing Model** | Sparse centers on dense field | Independent ROIs |
| **Launch Strategy** | Multiple kernels per iteration | Single kernel for all ROIs/iterations |
| **Host-Device Communication** | Roundtrip per iteration (A/b → host → solve → du/dv → device) | Fully device-resident |
| **Output Format** | Dense displacement fields (u,v per pixel) | Per-ROI displacement vectors |
| **Memory Usage** | Full-image buffers + per-center arrays | Per-ROI shared memory + global ROI array |

### Algorithmic Differences

#### Original `run_icgn`:
1. **Image Warping**: Warps entire current image using dense displacement field
2. **Gradient Computation**: Computes Ix,Iy,It for entire image
3. **Reduction**: Per-center reduction across warped image
4. **Solving**: Host-side 2×2 system solution for each center
5. **Update**: Scatters small updates to dense displacement field

#### Multi-ROI `k_icgn_multi_roi`:
1. **Patch Caching**: Loads reference patches to shared memory per ROI
2. **Direct Sampling**: Samples current image directly with current displacement
3. **Integrated Processing**: Computes gradients, accumulates Hessian/gradient per ROI
4. **Device Solving**: Warp-level 2×2 solution on GPU
5. **Independent Updates**: Each ROI maintains its own displacement state

### Performance Implications

#### When to Use `run_icgn`:
- **Dense Tracking**: When you need pixel-wise displacement fields
- **Large Images**: Full-image processing with sparse sampling points
- **Incremental Updates**: Building dense fields iteratively
- **Memory Constraints**: When shared memory per ROI would be insufficient

#### When to Use `k_icgn_multi_roi`:
- **Multi-ROI Processing**: Hundreds of independent regions
- **High Throughput**: Minimize kernel launch overhead
- **Real-time Applications**: Reduce latency from host roundtrips
- **Scalable DIC**: Easy parallelization across many subsets

### Computational Efficiency

- **Original**: O(image_size × n_centers) per iteration + host overhead
- **Multi-ROI**: O(∑ ROI_sizes) per iteration, fully parallel
- **Memory Bandwidth**: Multi-ROI reduces redundant texture accesses through caching
- **Occupancy**: Multi-ROI achieves higher occupancy with many small blocks

### Use Case Example

**Original `run_icgn`**:
```cpp
// Process ~100 centers on 1024x1024 image
run_icgn(d_ref, d_cur, w, h, pitch, d_centers, 100, 21,
         d_u_dense, d_v_dense, pitchF, 5);
```

**Multi-ROI `k_icgn_multi_roi`**:
```cpp
// Process 64 independent ROIs
run_icgn_multi_roi(d_ref, d_cur, w, h, pitch, d_rois, 64,
                   d_uv_out, 5, 21);
```

The multi-ROI design eliminates the need for dense displacement interpolation and enables true parallel processing of independent regions, making it ideal for modern DIC applications requiring high ROI counts.

1. **Shared Memory**: Limited by GPU's shared memory per block (typically 48-96 KB)
2. **Subset Size**: Large subsets (>64×64) may exceed shared memory capacity
3. **Divergence**: Minimal warp divergence due to uniform processing
4. **Precision**: Single-precision floating point throughout

## Future Enhancements

- **Multi-Warp Blocks**: Support larger ROIs with multiple warps per block
- **Hierarchical Reduction**: For very large subsets requiring multiple blocks
- **Advanced Interpolation**: Bicubic or Lanczos interpolation for sub-pixel accuracy
- **Robust Statistics**: Tukey biweight or similar for outlier rejection
- **Multi-Scale**: Coarse-to-fine pyramid approach for large displacements</content>
<parameter name="filePath">/home/madhav/Desktop/cuda-dic/Internship/Multi_ROI_CUDA_Kernel_Design.md