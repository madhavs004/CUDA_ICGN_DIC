#ifndef DIC_KERNELS_HPP
#define DIC_KERNELS_HPP

#include <stdint.h>
#include <cuda_runtime.h>

extern "C" {

// ─── Data Structures ────────────────────────────────────────────────────────

// First-order ICGN warp parameters (6 unknowns per subset center)
//
//   x' = x0 + u + (1 + ux)*Δx + uy*Δy
//   y' = y0 + v + vx*Δx + (1 + vy)*Δy
//
struct ICGNParams {
    float u, v;           // translation
    float ux, uy;         // ∂u/∂x, ∂u/∂y
    float vx, vy;         // ∂v/∂x, ∂v/∂y
};

// Precomputed data per subset center (computed once per reference frame)
struct ICGNPrecomp {
    float H_inv[36];      // 6×6 inverse Hessian (stored row-major, full matrix)
    float f_mean;         // reference subset mean intensity
    float f_norm;         // Δf = sqrt(Σ(f - f̄)²)
};

// ─── Texture Helper ─────────────────────────────────────────────────────────

cudaTextureObject_t makeTex2D_u8(const uint8_t* d_ptr, int w, int h, int pitch);

// ─── Warp Kernel ────────────────────────────────────────────────────────────

// Use CUDA built-in int2
using cuda_int2 = int2;

void launch_warp_tex(cudaTextureObject_t texObj, float* out, int w, int h,
                     int pitchFloats, const float* u, const float* v,
                     cudaStream_t stream = 0);

// ─── First-Order ICGN API ───────────────────────────────────────────────────

// Precompute Hessian inverse, reference mean/norm, and steepest descent images.
// Called once per reference frame (or when reference changes).
// d_sdi_store: device array of size nCenters * subset * subset * 6
//              stores the 6 steepest descent image values per pixel per center.
void precompute_icgn(cudaTextureObject_t texRef,
                     const cuda_int2* d_centers, int nCenters, int subset,
                     ICGNPrecomp* d_precomp, float* d_sdi_store,
                     cudaStream_t stream = 0);

// Run ICGN iterations. All computation on GPU — no host round-trips.
// params_inout: initial guess on entry, converged result on exit.
// d_converged: per-center flag (1 = converged, 0 = not)
void run_icgn(cudaTextureObject_t texRef, cudaTextureObject_t texCur,
              int w, int h,
              const cuda_int2* d_centers, int nCenters, int subset,
              ICGNParams* d_params, const ICGNPrecomp* d_precomp,
              const float* d_sdi_store,
              int max_iters, float conv_threshold,
              int* d_converged, cudaStream_t stream = 0);

// (Moved) scatter prototype with `step` appears later in this header.

// Scatter with validity mask creation.
// d_converged: convergence status per subset (1 = converged, 0 = not)
// d_valid_mask: output validity mask (1 = valid, 0 = invalid)
// strain_limit: maximum allowed strain magnitude (e.g., 10.0)
void scatter_params_to_fields_with_validity(const ICGNParams* d_params,
                                            const cuda_int2* d_centers, int nCenters,
                                            const int* d_converged,
                                            float* d_u_dense, float* d_v_dense,
                                            int w, int h, int pitchFloats,
                                            float* d_exx, float* d_eyy, float* d_exy,
                                            uint8_t* d_valid_mask,
                                            float strain_limit,
                                            cudaStream_t stream = 0);

// ─── Interpolation ──────────────────────────────────────────────────────────

// Bilinear interpolation of displacements from centers to dense grid
// roi_min/max: bounding box of valid ROI centers; if max < min, process full frame
void interpolate_displacement_dense(const float* d_u_sparse, const float* d_v_sparse,
                                    int w, int h, int pitchF,
                                    const cuda_int2* d_centers, int nCenters, int step,
                                    int roi_min_x, int roi_min_y, int roi_max_x, int roi_max_y,
                                    float* d_u_dense, float* d_v_dense,
                                    cudaStream_t stream = 0);

// ─── Strain ─────────────────────────────────────────────────────────────────

// Strain computation from dense displacement field (fallback: central differences)
void compute_strain_gpu(const float* d_u, const float* d_v, int w, int h, int pitchF,
                        float* d_exx, float* d_eyy, float* d_exy,
                        cudaStream_t stream = 0);

// Interpolate sparse strain values (at centers) to dense grid
// roi_min/max: bounding box of valid ROI centers; if max < min, process full frame
void interpolate_strain_dense(const float* d_exx_sparse, const float* d_eyy_sparse,
                              const float* d_exy_sparse,
                              int w, int h, int pitchF,
                              const cuda_int2* d_centers, int nCenters, int step,
                              int roi_min_x, int roi_min_y, int roi_max_x, int roi_max_y,
                              float* d_exx_dense, float* d_eyy_dense, float* d_exy_dense,
                              cudaStream_t stream = 0);

// ─── Spatial Grid for O(1) IDW ───────────────────────────────────────────────
//
// StrainGrid buckets ROI centers into a 2-D grid of (step × step) cells.
// Each pixel then only searches its local (2*CELL_HALF+1)² cell neighbourhood
// instead of all nCenters — reducing the IDW inner loop from O(N) to O(~50).
//
// Layout: CSR-style.
//   cell_start[cell]   … first index into cell_indices[] for this cell
//   cell_start[cell+1] … one-past-last index for this cell
//   cell_indices[k]    … ROI center index belonging to this cell

struct StrainGrid {
    int* d_cell_start;    // GPU array [grid_w * grid_h + 1]
    int* d_cell_indices;  // GPU array [nCenters]
    int  grid_w;
    int  grid_h;
    int  step;
    int  n_cells;         // grid_w * grid_h
    int  n_indices;       // allocated size of d_cell_indices (tracks nCenters)
};

// Build (or rebuild) the spatial grid from the current host-side center list.
// h_centers must be the same host vector used to upload d_centers to the GPU.
// Call this once after initial ROI load and again whenever hcenters changes.
void build_strain_spatial_grid(StrainGrid& g,
                               const cuda_int2* h_centers, int nCenters,
                               int w, int h, int step);

// Free GPU memory owned by a StrainGrid.
void free_strain_spatial_grid(StrainGrid& g);

// Fast drop-in replacement for interpolate_strain_dense using the spatial grid.
// Produces bit-identical output to the brute-force version; ~200–500x faster.
void interpolate_strain_dense_grid(
    const float* d_exx_sparse, const float* d_eyy_sparse, const float* d_exy_sparse,
    int w, int h, int pitchF,
    const cuda_int2* d_centers,
    const StrainGrid& g,
    float* d_exx_dense, float* d_eyy_dense, float* d_exy_dense,
    cudaStream_t stream = 0);

// Scatter ICGN parameters to dense displacement and strain fields.
// Writes u,v to d_u_dense/d_v_dense at center locations snapped to grid (using `step`).
void scatter_params_to_fields(const ICGNParams* d_params,
                              const cuda_int2* d_centers, int nCenters,
                              float* d_u_dense, float* d_v_dense,
                              int w, int h, int pitchFloats, int step,
                              float* d_exx, float* d_eyy, float* d_exy,
                              cudaStream_t stream = 0);

// ─── Safe Visualization Helpers ──────────────────────────────────────────────

// Compute min/max using only valid pixels (marked by validity mask).
// Returns false if valid sample count is too small.
// On success: min_val and max_val contain the computed range, valid_count contains number of valid pixels
bool compute_valid_minmax(const float* d_strain, const uint8_t* d_valid_mask,
                          int w, int h, int pitchFloats,
                          float& min_val, float& max_val, int& valid_count,
                          cudaStream_t stream = 0);

// Count invalid pixels (for debug logging)
int count_invalid_pixels(const uint8_t* d_valid_mask, int w, int h,
                         cudaStream_t stream = 0);

// ─── Cumulative Displacement Tracking ────────────────────────────────────────

// Accumulate incremental displacement into cumulative buffers:
//   cumul[i] += incr[i]
// Called at each re-reference event, before the incremental fields are reset.
void launch_accumulate_displacement(float* d_u_cumul, float* d_v_cumul,
                                     const float* d_u_incr, const float* d_v_incr,
                                     int w, int h, int pitchFloats,
                                     cudaStream_t stream = 0);

// Add two displacement fields element-wise:
//   out[i] = a[i] + b[i]
// Used to compute total displacement = cumulative + current incremental.
void launch_add_displacement_fields(float* d_out_u, float* d_out_v,
                                     const float* d_a_u, const float* d_a_v,
                                     const float* d_b_u, const float* d_b_v,
                                     int w, int h, int pitchFloats,
                                     cudaStream_t stream = 0);

// ─── DeepDIC Stub ───────────────────────────────────────────────────────────

void deepdic_infer_stub(const uint8_t* d_ref_u8, const uint8_t* d_cur_u8,
                        int w, int h, int pitchBytes,
                        float* d_u_out, float* d_v_out, cudaStream_t stream = 0);

} // extern "C"

#endif // DIC_KERNELS_HPP
