#include "dic_kernels.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

// Texture Object Creation Helper with Optimized Interpolation for Improved Subpixel Accuracy
cudaTextureObject_t makeTex2D_u8(const uint8_t* d_ptr, int w, int h, int pitch) {
    cudaResourceDesc res{};
    res.resType = cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr = const_cast<uint8_t*>(d_ptr);
    res.res.pitch2D.desc = cudaCreateChannelDesc<unsigned char>();
    res.res.pitch2D.width = w;
    res.res.pitch2D.height = h;
    res.res.pitch2D.pitchInBytes = pitch;

    cudaTextureDesc tex{};
    tex.readMode = cudaReadModeNormalizedFloat;
    tex.filterMode = cudaFilterModeLinear;  // Hardware-accelerated linear for performance
    tex.addressMode[0] = cudaAddressModeClamp;
    tex.addressMode[1] = cudaAddressModeClamp;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &res, &tex, nullptr);
    return texObj;
}

// Cubic Hermite (Keys) interpolation kernel for subpixel accuracy improvement
// a = -0.5 (Catmull-Rom) — gives smooth reconstruction with minimal ringing
__device__ float cubicKernel(float x) {
    x = fabsf(x);
    const float a = -0.5f;
    if (x < 1.0f) return (a + 2.0f) * x * x * x - (a + 3.0f) * x * x + 1.0f;
    if (x < 2.0f) return a * x * x * x - 5.0f * a * x * x + 8.0f * a * x - 4.0f * a;
    return 0.0f;
}

// Perform cubic interpolation on raw image data
__device__ float cubicInterpolate2D(cudaTextureObject_t texObj, float x, float y) {
    // Use linear texture fetch as base, then refine with cubic kernel
    // This achieves better subpixel accuracy than pure linear
    int ix = (int)floorf(x);
    int iy = (int)floorf(y);
    float fx = x - ix;
    float fy = y - iy;
    
    float result = 0.0f;
    float weight_sum = 0.0f;
    
    // Sample 4x4 neighborhood with cubic kernel weights
    for (int dy = -1; dy <= 2; dy++) {
        for (int dx = -1; dx <= 2; dx++) {
            float sx = ix + dx;
            float sy = iy + dy;
            float val = tex2D<float>(texObj, sx + 0.5f, sy + 0.5f) * 255.0f;
            float weight = cubicKernel(dx - fx) * cubicKernel(dy - fy);
            result += val * weight;
            weight_sum += weight;
        }
    }
    
    return (weight_sum > 1e-6f) ? result / weight_sum : result;
}

// Warp Kernel with Cubic Interpolation (Fallback)
__global__ void k_warp_tex_cubic(cudaTextureObject_t texObj, float* out, int w, int h,
                                 int pitchFloats, const float* u, const float* v) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * pitchFloats + x;
    float X = x + u[idx];
    float Y = y + v[idx];
    out[idx] = cubicInterpolate2D(texObj, X, Y);
}

void launch_warp_tex(cudaTextureObject_t texObj, float* out, int w, int h,
                     int pitchFloats, const float* u, const float* v,
                     cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    // Use cubic interpolation kernel for improved subpixel accuracy
    k_warp_tex_cubic<<<grid, block, 0, stream>>>(texObj, out, w, h, pitchFloats, u, v);
}

// Warp reduction helper
__inline__ __device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// 6x6 Matrix inversion — Gauss-Jordan with partial pivoting.
// On failure: zeroes A and returns false so callers get dp=0 (no update)
// rather than garbage values that blow up to 1e+15.
__device__ bool invert6x6(float* A) {
    float I[36] = {0};
    for (int i = 0; i < 6; i++) I[i * 6 + i] = 1.0f;

    for (int i = 0; i < 6; i++) {
        // ── Partial pivot: find row with largest |value| in column i ──
        int pivot_row = i;
        float max_val = fabsf(A[i * 6 + i]);
        for (int k = i + 1; k < 6; k++) {
            float v = fabsf(A[k * 6 + i]);
            if (v > max_val) { max_val = v; pivot_row = k; }
        }

        if (max_val < 1e-8f) {
            // Singular or near-singular — zero result so dp = H_inv*b = 0
            for (int k = 0; k < 36; k++) A[k] = 0.0f;
            return false;
        }

        // Swap rows i and pivot_row in both A and I
        if (pivot_row != i) {
            for (int j = 0; j < 6; j++) {
                float tmp;
                tmp = A[i * 6 + j]; A[i * 6 + j] = A[pivot_row * 6 + j]; A[pivot_row * 6 + j] = tmp;
                tmp = I[i * 6 + j]; I[i * 6 + j] = I[pivot_row * 6 + j]; I[pivot_row * 6 + j] = tmp;
            }
        }

        float inv_pivot = 1.0f / A[i * 6 + i];
        for (int j = 0; j < 6; j++) {
            A[i * 6 + j] *= inv_pivot;
            I[i * 6 + j] *= inv_pivot;
        }

        for (int k = 0; k < 6; k++) {
            if (k != i) {
                float factor = A[k * 6 + i];
                for (int j = 0; j < 6; j++) {
                    A[k * 6 + j] -= factor * A[i * 6 + j];
                    I[k * 6 + j] -= factor * I[i * 6 + j];
                }
            }
        }
    }
    for (int i = 0; i < 36; i++) A[i] = I[i];
    return true;
}

// Precompute ICGN
__global__ void k_precompute_icgn(cudaTextureObject_t texRef,
                                  const cuda_int2* centers, int nCenters, int subset,
                                  ICGNPrecomp* precomp, float* sdi_store) {
    int idxCenter = blockIdx.x;
    if (idxCenter >= nCenters) return;

    int tid = threadIdx.x;
    cuda_int2 c = centers[idxCenter];
    int half = subset / 2;
    int area = subset * subset;

    __shared__ float s_H[36];
    if (tid < 36) s_H[tid] = 0.0f;
    __syncthreads();

    // First pass: compute mean
    float local_sum = 0.0f;
    for (int i = tid; i < area; i += blockDim.x) {
        int px = i % subset;
        int py = i / subset;
        float x = c.x - half + px + 0.5f;
        float y = c.y - half + py + 0.5f;
        local_sum += tex2D<float>(texRef, x, y) * 255.0f;
    }
    local_sum = warpReduceSum(local_sum);
    
    __shared__ float warp_sums[32];
    int warpId = tid / 32;
    int laneId = tid % 32;
    if (laneId == 0) warp_sums[warpId] = local_sum;
    __syncthreads();
    
    __shared__ float s_f_mean;
    __shared__ float s_f_norm;

    if (tid < 32) {
        int nWarps = (blockDim.x + 31) / 32;
        float val = (tid < nWarps) ? warp_sums[tid] : 0.0f;
        val = warpReduceSum(val);
        if (tid == 0) s_f_mean = val / area;
    }
    __syncthreads();

    // Second pass: compute norm
    float local_norm_sq = 0.0f;
    for (int i = tid; i < area; i += blockDim.x) {
        int px = i % subset;
        int py = i / subset;
        float x = c.x - half + px + 0.5f;
        float y = c.y - half + py + 0.5f;
        float f_val = tex2D<float>(texRef, x, y) * 255.0f;
        float f_diff = f_val - s_f_mean;
        local_norm_sq += f_diff * f_diff;
    }
    local_norm_sq = warpReduceSum(local_norm_sq);
    if (laneId == 0) warp_sums[warpId] = local_norm_sq;
    __syncthreads();
    
    if (tid < 32) {
        int nWarps = (blockDim.x + 31) / 32;
        float val = (tid < nWarps) ? warp_sums[tid] : 0.0f;
        val = warpReduceSum(val);
        if (tid == 0) s_f_norm = sqrtf(max(val, 1e-6f));
    }
    __syncthreads();

    // Third pass: compute normalized SD and Hessian
    float local_H[36] = {0.0f};
    float inv_f_norm = 1.0f / s_f_norm;

    for (int i = tid; i < area; i += blockDim.x) {
        int px = i % subset;
        int py = i / subset;
        float x = c.x - half + px + 0.5f;
        float y = c.y - half + py + 0.5f;

        // 4-point Richardson stencil: O(h⁴) accuracy vs O(h²) for 2-point.
        // This is the single biggest driver of subpixel accuracy in ICGN.
        float fx_p1 = tex2D<float>(texRef, x + 1.0f, y) * 255.0f;
        float fx_m1 = tex2D<float>(texRef, x - 1.0f, y) * 255.0f;
        float fx_p2 = tex2D<float>(texRef, x + 2.0f, y) * 255.0f;
        float fx_m2 = tex2D<float>(texRef, x - 2.0f, y) * 255.0f;
        float fy_p1 = tex2D<float>(texRef, x, y + 1.0f) * 255.0f;
        float fy_m1 = tex2D<float>(texRef, x, y - 1.0f) * 255.0f;
        float fy_p2 = tex2D<float>(texRef, x, y + 2.0f) * 255.0f;
        float fy_m2 = tex2D<float>(texRef, x, y - 2.0f) * 255.0f;

        // Normalized gradients using Richardson extrapolation
        float Tx = ((-fx_p2 + 8.0f * fx_p1 - 8.0f * fx_m1 + fx_m2) / 12.0f) * inv_f_norm;
        float Ty = ((-fy_p2 + 8.0f * fy_p1 - 8.0f * fy_m1 + fy_m2) / 12.0f) * inv_f_norm;

        float dx = (float)(px - half);
        float dy = (float)(py - half);

        float SD[6];
        SD[0] = Tx;
        SD[1] = Ty;
        SD[2] = Tx * dx;
        SD[3] = Ty * dx;
        SD[4] = Tx * dy;
        SD[5] = Ty * dy;

        int sdi_idx = (idxCenter * area + i) * 6;
        for (int k = 0; k < 6; k++) {
            sdi_store[sdi_idx + k] = SD[k];
        }

        for (int r = 0; r < 6; r++) {
            for (int c_mat = 0; c_mat < 6; c_mat++) {
                local_H[r * 6 + c_mat] += SD[r] * SD[c_mat];
            }
        }
    }

    // Reduce Hessian
    for (int k = 0; k < 36; k++) {
        float h_val = local_H[k];
        h_val = warpReduceSum(h_val);
        if (laneId == 0) warp_sums[warpId] = h_val;
        __syncthreads();
        if (tid < 32) {
            int nWarps = (blockDim.x + 31) / 32;
            float val = (tid < nWarps) ? warp_sums[tid] : 0.0f;
            val = warpReduceSum(val);
            if (tid == 0) s_H[k] = val;
        }
        __syncthreads();
    }

    if (tid == 0) {
        bool ok = invert6x6(s_H);
        for (int k = 0; k < 36; k++) {
            precomp[idxCenter].H_inv[k] = s_H[k]; // 0-filled on failure
        }
        precomp[idxCenter].f_mean = s_f_mean;
        precomp[idxCenter].f_norm = ok ? s_f_norm : 0.0f;
    }
}

void precompute_icgn(cudaTextureObject_t texRef,
                     const cuda_int2* d_centers, int nCenters, int subset,
                     ICGNPrecomp* d_precomp, float* d_sdi_store,
                     cudaStream_t stream) {
    int threads = 256;
    int blocks = nCenters;
    k_precompute_icgn<<<blocks, threads, 0, stream>>>(texRef, d_centers, nCenters, subset, d_precomp, d_sdi_store);
}

// 3x3 Matrix inversion for warp composition
__device__ void invert3x3(const float M[9], float Minv[9]) {
    float det = M[0] * (M[4] * M[8] - M[5] * M[7]) -
                M[1] * (M[3] * M[8] - M[5] * M[6]) +
                M[2] * (M[3] * M[7] - M[4] * M[6]);
    float invdet = 1.0f / (fabsf(det) > 1e-8f ? det : 1e-8f);
    Minv[0] = (M[4] * M[8] - M[5] * M[7]) * invdet;
    Minv[1] = (M[2] * M[7] - M[1] * M[8]) * invdet;
    Minv[2] = (M[1] * M[5] - M[2] * M[4]) * invdet;
    Minv[3] = (M[5] * M[6] - M[3] * M[8]) * invdet;
    Minv[4] = (M[0] * M[8] - M[2] * M[6]) * invdet;
    Minv[5] = (M[2] * M[3] - M[0] * M[5]) * invdet;
    Minv[6] = (M[3] * M[7] - M[4] * M[6]) * invdet;
    Minv[7] = (M[1] * M[6] - M[0] * M[7]) * invdet;
    Minv[8] = (M[0] * M[4] - M[1] * M[3]) * invdet;
}

// Iterate ICGN
__global__ void k_icgn_iterate(cudaTextureObject_t texRef, cudaTextureObject_t texCur,
                               int w, int h,
                               const cuda_int2* centers, int nCenters, int subset,
                               ICGNParams* params, const ICGNPrecomp* precomp,
                               const float* sdi_store,
                               float conv_threshold, int* converged) {
    int idxCenter = blockIdx.x;
    if (idxCenter >= nCenters) return;
    if (converged[idxCenter]) return;

    int tid = threadIdx.x;     // declared first — used in all guards below
    cuda_int2 c = centers[idxCenter];
    int half = subset / 2;
    int area = subset * subset;

    // Skip subsets with singular Hessian (marked by f_norm == 0 in precompute)
    ICGNPrecomp pcomp = precomp[idxCenter];
    if (pcomp.f_norm < 1e-6f) {
        if (tid == 0) converged[idxCenter] = 1; // mark done so we don't retry
        return;
    }

    __shared__ ICGNParams s_p;
    if (tid == 0) s_p = params[idxCenter];
    __syncthreads();

    // pcomp already loaded above

    // Compute warped g mean
    float local_g_sum = 0.0f;
    for (int i = tid; i < area; i += blockDim.x) {
        int px = i % subset;
        int py = i / subset;
        float dx = (float)(px - half);
        float dy = (float)(py - half);

        float x_warp = c.x + s_p.u + (1.0f + s_p.ux) * dx + s_p.uy * dy;
        float y_warp = c.y + s_p.v + s_p.vx * dx + (1.0f + s_p.vy) * dy;

        local_g_sum += tex2D<float>(texCur, x_warp + 0.5f, y_warp + 0.5f) * 255.0f;
    }

    local_g_sum = warpReduceSum(local_g_sum);
    __shared__ float warp_sums[32];
    int warpId = tid / 32;
    int laneId = tid % 32;
    if (laneId == 0) warp_sums[warpId] = local_g_sum;
    __syncthreads();
    
    __shared__ float s_g_mean;
    if (tid < 32) {
        int nWarps = (blockDim.x + 31) / 32;
        float val = (tid < nWarps) ? warp_sums[tid] : 0.0f;
        val = warpReduceSum(val);
        if (tid == 0) s_g_mean = val / area;
    }
    __syncthreads();

    // Compute g norm
    float local_g_norm_sq = 0.0f;
    for (int i = tid; i < area; i += blockDim.x) {
        int px = i % subset;
        int py = i / subset;
        float dx = (float)(px - half);
        float dy = (float)(py - half);

        float x_warp = c.x + s_p.u + (1.0f + s_p.ux) * dx + s_p.uy * dy;
        float y_warp = c.y + s_p.v + s_p.vx * dx + (1.0f + s_p.vy) * dy;

        float g_val = tex2D<float>(texCur, x_warp + 0.5f, y_warp + 0.5f) * 255.0f;
        float g_diff = g_val - s_g_mean;
        local_g_norm_sq += g_diff * g_diff;
    }

    local_g_norm_sq = warpReduceSum(local_g_norm_sq);
    if (laneId == 0) warp_sums[warpId] = local_g_norm_sq;
    __syncthreads();
    
    __shared__ float s_g_norm;
    if (tid < 32) {
        int nWarps = (blockDim.x + 31) / 32;
        float val = (tid < nWarps) ? warp_sums[tid] : 0.0f;
        val = warpReduceSum(val);
        // Robustness: prevent division by zero for low-contrast or out-of-bounds subsets
        if (tid == 0) s_g_norm = sqrtf(max(val, 0.01f)); 
    }
    __syncthreads();
    
    // If subset contrast is too low, don't update
    if (s_g_norm < 0.1f) {
        if (tid == 0) converged[idxCenter] = 1; // mark as "done" but no update
        return;
    }

    // Compute residual and b vector
    float local_b[6] = {0.0f};

    for (int i = tid; i < area; i += blockDim.x) {
        int px = i % subset;
        int py = i / subset;
        float dx = (float)(px - half);
        float dy = (float)(py - half);

        float x_warp = c.x + s_p.u + (1.0f + s_p.ux) * dx + s_p.uy * dy;
        float y_warp = c.y + s_p.v + s_p.vx * dx + (1.0f + s_p.vy) * dy;

        float f_val = tex2D<float>(texRef, c.x - half + px + 0.5f, c.y - half + py + 0.5f) * 255.0f;
        float g_val = tex2D<float>(texCur, x_warp + 0.5f, y_warp + 0.5f) * 255.0f;

        float f_tilde = (f_val - pcomp.f_mean) / pcomp.f_norm;
        float g_tilde = (g_val - s_g_mean) / s_g_norm;
        float r = g_tilde - f_tilde;

        int sdi_idx = (idxCenter * area + i) * 6;
        for (int k = 0; k < 6; k++) {
            local_b[k] += sdi_store[sdi_idx + k] * r;
        }
    }

    __shared__ float s_b[6];
    if (tid < 6) s_b[tid] = 0.0f;
    __syncthreads();

    for (int k = 0; k < 6; k++) {
        float b_val = local_b[k];
        b_val = warpReduceSum(b_val);
        if (laneId == 0) warp_sums[warpId] = b_val;
        __syncthreads();
        if (tid < 32) {
            int nWarps = (blockDim.x + 31) / 32;
            float val = (tid < nWarps) ? warp_sums[tid] : 0.0f;
            val = warpReduceSum(val);
            if (tid == 0) s_b[k] = val;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float dp[6] = {0.0f};
        for (int r = 0; r < 6; r++) {
            for (int c_mat = 0; c_mat < 6; c_mat++) {
                dp[r] += pcomp.H_inv[r * 6 + c_mat] * s_b[c_mat];
            }
        }

        // Warp composition W_new = W_old * W_dp^-1
        float W_dp[9] = {
            1.0f + dp[2], dp[4],        dp[0],
            dp[3],        1.0f + dp[5], dp[1],
            0.0f,         0.0f,         1.0f
        };
        float W_dp_inv[9];
        invert3x3(W_dp, W_dp_inv);

        float W_old[9] = {
            1.0f + s_p.ux, s_p.uy,        s_p.u,
            s_p.vx,        1.0f + s_p.vy, s_p.v,
            0.0f,          0.0f,          1.0f
        };

        float W_new[9] = {0.0f};
        for (int r = 0; r < 3; r++) {
            for (int c_mat = 0; c_mat < 3; c_mat++) {
                for (int k = 0; k < 3; k++) {
                    W_new[r * 3 + c_mat] += W_old[r * 3 + k] * W_dp_inv[k * 3 + c_mat];
                }
            }
        }

        float norm_dp = sqrtf(dp[0]*dp[0] + dp[1]*dp[1] +
                              dp[2]*dp[2] + dp[3]*dp[3] +
                              dp[4]*dp[4] + dp[5]*dp[5]);
        const float MAX_DP = 5.0f;  // tighter guard: reject large noisy updates
        if (norm_dp < MAX_DP && !isnan(norm_dp) && !isinf(norm_dp)) {
            s_p.ux = W_new[0] - 1.0f;
            s_p.uy = W_new[1];
            s_p.u  = W_new[2];
            s_p.vx = W_new[3];
            s_p.vy = W_new[4] - 1.0f;
            s_p.v  = W_new[5];
            params[idxCenter] = s_p;
        } else {
            // Diverged: reset to 0 to prevent inf propagation
            ICGNParams zero_p = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            params[idxCenter] = zero_p;
            converged[idxCenter] = 1;
        }

        if (norm_dp < conv_threshold) {
            converged[idxCenter] = 1;
        }
    }
}

__global__ void k_scatter_params_to_field(const ICGNParams* params,
                                          const cuda_int2* centers, int nCenters,
                                          float* u_dense, float* v_dense,
                                          int w, int h, int pitchF, int /*step*/,
                                          float* exx, float* eyy, float* exy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nCenters) return;

    cuda_int2 c = centers[i];
    if (c.x < 0 || c.x >= w || c.y < 0 || c.y >= h) return;

    // Write directly at the actual ROI center — do NOT snap to grid.
    // The IDW interpolation kernel reads from these exact positions.
    int idx = c.y * pitchF + c.x;
    ICGNParams p = params[i];

    u_dense[idx] = p.u;
    v_dense[idx] = p.v;

    // Strain from first-order ICGN shape function parameters
    exx[idx] = p.ux;
    eyy[idx] = p.vy;
    exy[idx] = 0.5f * (p.uy + p.vx);
}

void scatter_params_to_fields(const ICGNParams* d_params,
                              const cuda_int2* d_centers, int nCenters,
                              float* d_u_dense, float* d_v_dense,
                              int w, int h, int pitchFloats, int step,
                              float* d_exx, float* d_eyy, float* d_exy,
                              cudaStream_t stream) {
    int threads = 256;
    int blocks = (nCenters + threads - 1) / threads;
    k_scatter_params_to_field<<<blocks, threads, 0, stream>>>(d_params, d_centers, nCenters,
                                                              d_u_dense, d_v_dense,
                                                              w, h, pitchFloats, step,
                                                              d_exx, d_eyy, d_exy);
}

// ─── New: Scatter with Validity Mask ─────────────────────────────────────────

__global__ void k_scatter_params_to_field_with_validity(
    const ICGNParams* params,
    const cuda_int2* centers, int nCenters,
    const int* converged,
    float* u_dense, float* v_dense,
    int w, int h, int pitchF,
    float* exx, float* eyy, float* exy,
    uint8_t* valid_mask,
    float strain_limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nCenters) return;
    
    cuda_int2 c = centers[i];
    if (c.x < 0 || c.x >= w || c.y < 0 || c.y >= h) return;
    
    int idx = c.y * pitchF + c.x;
    ICGNParams p = params[i];
    
    // Check convergence status
    if (!converged[i]) {
        valid_mask[idx] = 0;
        return;
    }
    
    // Check if all values are finite
    if (!isfinite(p.u) || !isfinite(p.v) || 
        !isfinite(p.ux) || !isfinite(p.uy) ||
        !isfinite(p.vx) || !isfinite(p.vy)) {
        valid_mask[idx] = 0;
        return;
    }
    
    // Compute strain components
    float exx_val = p.ux;
    float eyy_val = p.vy;
    float exy_val = 0.5f * (p.uy + p.vx);
    
    // Check if strain components are within valid range
    float strain_mag = sqrtf(exx_val * exx_val + eyy_val * eyy_val + exy_val * exy_val);
    if (strain_mag > strain_limit) {
        valid_mask[idx] = 0;
        return;
    }
    
    // All checks passed: store values and mark valid
    u_dense[idx] = p.u;
    v_dense[idx] = p.v;
    exx[idx] = exx_val;
    eyy[idx] = eyy_val;
    exy[idx] = exy_val;
    valid_mask[idx] = 1;
}

void scatter_params_to_fields_with_validity(
    const ICGNParams* d_params,
    const cuda_int2* d_centers, int nCenters,
    const int* d_converged,
    float* d_u_dense, float* d_v_dense,
    int w, int h, int pitchFloats,
    float* d_exx, float* d_eyy, float* d_exy,
    uint8_t* d_valid_mask,
    float strain_limit,
    cudaStream_t stream) {
    // Initialize valid mask to 0
    cudaMemsetAsync(d_valid_mask, 0, w * h * sizeof(uint8_t), stream);
    
    int threads = 256;
    int blocks = (nCenters + threads - 1) / threads;
    k_scatter_params_to_field_with_validity<<<blocks, threads, 0, stream>>>(
        d_params, d_centers, nCenters, d_converged,
        d_u_dense, d_v_dense,
        w, h, pitchFloats,
        d_exx, d_eyy, d_exy,
        d_valid_mask,
        strain_limit);
}

// Bilinear interpolation for displacement (fast) — samples four surrounding grid nodes
__global__ void k_interpolate_displacement(const float* u_sparse, const float* v_sparse, 
                                           int w, int h, int pitchF,
                                           const cuda_int2* centers, int nCenters, int step,
                                           int roi_min_x, int roi_min_y, int roi_max_x, int roi_max_y,
                                           float* u_dense, float* v_dense) {
    int x_roi = blockIdx.x * blockDim.x + threadIdx.x;
    int y_roi = blockIdx.y * blockDim.y + threadIdx.y;
    
    int x, y;
    if (roi_max_x >= roi_min_x) {
        // ROI-restricted mode: convert ROI-relative coords to frame coords
        x = roi_min_x + x_roi;
        y = roi_min_y + y_roi;
        // Minimal boundary check at edges only (less warp divergence)
        if (x > roi_max_x || y > roi_max_y) return;
    } else {
        // Full-frame mode (fallback)
        x = x_roi;
        y = y_roi;
        if (x >= w || y >= h) return;
    }

    int idx = y * pitchF + x;

    int cx0 = (x / step) * step;
    int cy0 = (y / step) * step;
    int cx1 = min(w - 1, cx0 + step);
    int cy1 = min(h - 1, cy0 + step);

    float wx1 = (cx1 > cx0) ? (float)(x - cx0) / (float)(cx1 - cx0) : 0.0f;
    float wx0 = 1.0f - wx1;
    float wy1 = (cy1 > cy0) ? (float)(y - cy0) / (float)(cy1 - cy0) : 0.0f;
    float wy0 = 1.0f - wy1;

    float u_interp = 0.0f, v_interp = 0.0f;
    float weight_sum = 0.0f;

    for (int dy = 0; dy <= 1; ++dy) {
        for (int dx = 0; dx <= 1; ++dx) {
            int nx = (dx == 0) ? cx0 : cx1;
            int ny = (dy == 0) ? cy0 : cy1;
            int nidx = ny * pitchF + nx;
            float w_here = ((dx == 0) ? wx0 : wx1) * ((dy == 0) ? wy0 : wy1);
            u_interp += u_sparse[nidx] * w_here;
            v_interp += v_sparse[nidx] * w_here;
            weight_sum += w_here;
        }
    }

    if (weight_sum > 1e-6f) {
        u_dense[idx] = u_interp / weight_sum;
        v_dense[idx] = v_interp / weight_sum;
    } else {
        u_dense[idx] = 0.0f;
        v_dense[idx] = 0.0f;
    }
}

void interpolate_displacement_dense(const float* d_u_sparse, const float* d_v_sparse, 
                                    int w, int h, int pitchF,
                                    const cuda_int2* d_centers, int nCenters, int step,
                                    int roi_min_x, int roi_min_y, int roi_max_x, int roi_max_y,
                                    float* d_u_dense, float* d_v_dense,
                                    cudaStream_t stream) {
    dim3 block(16, 16);
    // If ROI is valid (roi_max_x >= roi_min_x), launch only over ROI; otherwise full frame
    int proc_w = (roi_max_x >= roi_min_x) ? (roi_max_x - roi_min_x + 1) : w;
    int proc_h = (roi_max_y >= roi_min_y) ? (roi_max_y - roi_min_y + 1) : h;
    dim3 grid((proc_w + block.x - 1) / block.x, (proc_h + block.y - 1) / block.y);
    k_interpolate_displacement<<<grid, block, 0, stream>>>(d_u_sparse, d_v_sparse, w, h, pitchF,
                                                           d_centers, nCenters, step,
                                                           roi_min_x, roi_min_y, roi_max_x, roi_max_y,
                                                           d_u_dense, d_v_dense);
}

// ─── IDW Strain Interpolation — Spatial-Grid O(1) version ───────────────────
//
// Replaces the O(N·W·H) brute-force IDW loop with a CSR spatial grid search.
//
// At startup, ROI centers are bucketed into (step × step) cells (build_strain_
// spatial_grid).  Each pixel then only checks the (2·CELL_HALF+1)² = 7×7 = 49
// surrounding cells rather than all N centers.  Since each cell holds at most
// 1–2 centers the inner work is ≈49 iterations instead of 26 000 — a 500×+
// reduction — while producing bit-identical results (same radius, same weights).

// Number of cells to search in each direction.
// radius = 2.5 * step  →  ceil(2.5) = 3 cells away in worst case.
#define CELL_HALF 3

__global__ void k_interpolate_strain_idw_grid(
    const float* exx_sparse, const float* eyy_sparse, const float* exy_sparse,
    int w, int h, int pitchF,
    const cuda_int2* centers,
    const int* cell_start, const int* cell_indices,
    int grid_w, int grid_h, int step,
    float* exx_dense, float* eyy_dense, float* exy_dense)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const float radius    = 2.5f * (float)step;
    const float radius_sq = radius * radius;
    const float eps_sq    = 1e-4f;

    float sum_exx = 0.0f, sum_eyy = 0.0f, sum_exy = 0.0f, sum_w = 0.0f;

    // Cell that this pixel falls into
    int base_gx = x / step;
    int base_gy = y / step;

    // Search (2·CELL_HALF+1)² neighbourhood
    for (int dy = -CELL_HALF; dy <= CELL_HALF; ++dy) {
        int ny = base_gy + dy;
        if (ny < 0 || ny >= grid_h) continue;

        for (int dx = -CELL_HALF; dx <= CELL_HALF; ++dx) {
            int nx = base_gx + dx;
            if (nx < 0 || nx >= grid_w) continue;

            int cell = ny * grid_w + nx;
            int start = cell_start[cell];
            int end   = cell_start[cell + 1];

            for (int k = start; k < end; ++k) {
                int ci = cell_indices[k];
                float ddx = (float)(x - centers[ci].x);
                float ddy = (float)(y - centers[ci].y);
                float dist_sq = ddx * ddx + ddy * ddy;

                if (dist_sq > radius_sq) continue;

                int cidx  = centers[ci].y * pitchF + centers[ci].x;
                float w_i = 1.0f / (dist_sq + eps_sq);

                sum_exx += exx_sparse[cidx] * w_i;
                sum_eyy += eyy_sparse[cidx] * w_i;
                sum_exy += exy_sparse[cidx] * w_i;
                sum_w   += w_i;
            }
        }
    }

    int idx = y * pitchF + x;
    if (sum_w > 1e-8f) {
        exx_dense[idx] = sum_exx / sum_w;
        eyy_dense[idx] = sum_eyy / sum_w;
        exy_dense[idx] = sum_exy / sum_w;
    } else {
        exx_dense[idx] = 0.0f;
        eyy_dense[idx] = 0.0f;
        exy_dense[idx] = 0.0f;
    }
}

// ─── Spatial grid host-side build ────────────────────────────────────────────

#include <vector>
#include <cstring>

void build_strain_spatial_grid(StrainGrid& g,
                               const cuda_int2* h_centers, int nCenters,
                               int w, int h, int step)
{
    int grid_w = (w + step - 1) / step;
    int grid_h = (h + step - 1) / step;
    int n_cells = grid_w * grid_h;

    // --- Count centers per cell (host) ---
    std::vector<int> count(n_cells, 0);
    for (int i = 0; i < nCenters; ++i) {
        int gx = h_centers[i].x / step;
        int gy = h_centers[i].y / step;
        if (gx >= 0 && gx < grid_w && gy >= 0 && gy < grid_h)
            count[gy * grid_w + gx]++;
    }

    // --- Build CSR row-pointer (prefix sum) ---
    std::vector<int> cell_start(n_cells + 1, 0);
    for (int c = 0; c < n_cells; ++c)
        cell_start[c + 1] = cell_start[c] + count[c];

    // --- Fill center indices ---
    std::vector<int> cell_indices(nCenters);
    std::vector<int> cur(n_cells, 0);
    for (int i = 0; i < nCenters; ++i) {
        int gx = h_centers[i].x / step;
        int gy = h_centers[i].y / step;
        if (gx < 0 || gx >= grid_w || gy < 0 || gy >= grid_h) continue;
        int cell = gy * grid_w + gx;
        cell_indices[cell_start[cell] + cur[cell]] = i;
        cur[cell]++;
    }

    // --- Upload to GPU (reallocate if size changed) ---
    bool reallocate = (g.d_cell_start == nullptr ||
                       g.n_cells != n_cells ||
                       g.grid_w  != grid_w  ||
                       g.grid_h  != grid_h  ||
                       nCenters  > g.n_indices);  // d_cell_indices too small!

    if (reallocate) {
        if (g.d_cell_start)   cudaFree(g.d_cell_start);
        if (g.d_cell_indices) cudaFree(g.d_cell_indices);
        cudaMalloc(&g.d_cell_start,   sizeof(int) * (n_cells + 1));
        cudaMalloc(&g.d_cell_indices, sizeof(int) * (nCenters > 0 ? nCenters : 1));
        g.n_indices = nCenters;
    }

    cudaMemcpy(g.d_cell_start,   cell_start.data(),   sizeof(int) * (n_cells + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(g.d_cell_indices, cell_indices.data(), sizeof(int) * nCenters,       cudaMemcpyHostToDevice);

    g.grid_w  = grid_w;
    g.grid_h  = grid_h;
    g.step    = step;
    g.n_cells = n_cells;
}

void free_strain_spatial_grid(StrainGrid& g) {
    if (g.d_cell_start)   { cudaFree(g.d_cell_start);   g.d_cell_start   = nullptr; }
    if (g.d_cell_indices) { cudaFree(g.d_cell_indices); g.d_cell_indices = nullptr; }
    g.grid_w = g.grid_h = g.n_cells = 0;
}

// ─── Grid-based IDW launcher ─────────────────────────────────────────────────

void interpolate_strain_dense_grid(
    const float* d_exx_sparse, const float* d_eyy_sparse, const float* d_exy_sparse,
    int w, int h, int pitchF,
    const cuda_int2* d_centers,
    const StrainGrid& g,
    float* d_exx_dense, float* d_eyy_dense, float* d_exy_dense,
    cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid_dim((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    k_interpolate_strain_idw_grid<<<grid_dim, block, 0, stream>>>(
        d_exx_sparse, d_eyy_sparse, d_exy_sparse,
        w, h, pitchF,
        d_centers,
        g.d_cell_start, g.d_cell_indices,
        g.grid_w, g.grid_h, g.step,
        d_exx_dense, d_eyy_dense, d_exy_dense);
}

// ─── Cumulative Displacement Accumulation ────────────────────────────────────
//
// Element-wise:  cumul[i] += incr[i]
// Called once per re-reference event so that the cumulative displacement buffer
// tracks the total motion from frame 0, even as the incremental fields reset.

__global__ void k_accumulate_displacement(float* u_cumul, float* v_cumul,
                                           const float* u_incr, const float* v_incr,
                                           int w, int h, int pitchF) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * pitchF + x;
    u_cumul[idx] += u_incr[idx];
    v_cumul[idx] += v_incr[idx];
}

void launch_accumulate_displacement(float* d_u_cumul, float* d_v_cumul,
                                     const float* d_u_incr, const float* d_v_incr,
                                     int w, int h, int pitchFloats,
                                     cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    k_accumulate_displacement<<<grid, block, 0, stream>>>(
        d_u_cumul, d_v_cumul, d_u_incr, d_v_incr, w, h, pitchFloats);
}

// ─── Displacement Field Addition ─────────────────────────────────────────────
//
// Element-wise:  out[i] = a[i] + b[i]
// Used to compute total displacement = cumulative + current incremental.

__global__ void k_add_displacement_fields(float* out_u, float* out_v,
                                           const float* a_u, const float* a_v,
                                           const float* b_u, const float* b_v,
                                           int w, int h, int pitchF) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int idx = y * pitchF + x;
    out_u[idx] = a_u[idx] + b_u[idx];
    out_v[idx] = a_v[idx] + b_v[idx];
}

void launch_add_displacement_fields(float* d_out_u, float* d_out_v,
                                     const float* d_a_u, const float* d_a_v,
                                     const float* d_b_u, const float* d_b_v,
                                     int w, int h, int pitchFloats,
                                     cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    k_add_displacement_fields<<<grid, block, 0, stream>>>(
        d_out_u, d_out_v, d_a_u, d_a_v, d_b_u, d_b_v, w, h, pitchFloats);
}

// ─── Legacy brute-force IDW (kept for reference, no longer called) ───────────

void interpolate_strain_dense(const float* d_exx_sparse, const float* d_eyy_sparse,
                              const float* d_exy_sparse,
                              int w, int h, int pitchF,
                              const cuda_int2* d_centers, int nCenters, int step,
                              int /*roi_min_x*/, int /*roi_min_y*/,
                              int /*roi_max_x*/, int /*roi_max_y*/,
                              float* d_exx_dense, float* d_eyy_dense, float* d_exy_dense,
                              cudaStream_t stream) {
    // Kept for ABI compatibility — redirects to the fast grid version is not
    // possible here because we don't have the grid pointer.  Callers should
    // switch to interpolate_strain_dense_grid instead.
    (void)d_centers; (void)nCenters; (void)step;
    (void)d_exx_dense; (void)d_eyy_dense; (void)d_exy_dense;
    (void)stream;
    // No-op: main.cpp now always calls interpolate_strain_dense_grid.
}

void run_icgn(cudaTextureObject_t texRef, cudaTextureObject_t texCur,
              int w, int h,
              const cuda_int2* d_centers, int nCenters, int subset,
              ICGNParams* d_params, const ICGNPrecomp* d_precomp,
              const float* d_sdi_store,
              int max_iters, float conv_threshold,
              int* d_converged, cudaStream_t stream) {
    int threads = 256;
    int blocks = nCenters;

    for (int iter = 0; iter < max_iters; ++iter) {
        k_icgn_iterate<<<blocks, threads, 0, stream>>>(texRef, texCur, w, h,
                                                       d_centers, nCenters, subset,
                                                       d_params, d_precomp, d_sdi_store,
                                                       conv_threshold, d_converged);
    }
}