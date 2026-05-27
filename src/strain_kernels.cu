#include "dic_kernels.hpp"
#include <cuda_runtime.h>

__global__ void k_compute_strain(const float* u, const float* v, int w, int h, int pitchF,
                                 float* exx, float* eyy, float* exy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || x >= w-1 || y < 1 || y >= h-1) return;
    int idx = y * pitchF + x;

    float du_dx = 0.5f * (u[idx + 1] - u[idx - 1]);
    float du_dy = 0.5f * (u[idx + pitchF] - u[idx - pitchF]);
    float dv_dx = 0.5f * (v[idx + 1] - v[idx - 1]);
    float dv_dy = 0.5f * (v[idx + pitchF] - v[idx - pitchF]);

    exx[idx] = du_dx;
    eyy[idx] = dv_dy;
    exy[idx] = 0.5f * (du_dy + dv_dx);
}

void compute_strain_gpu(const float* d_u, const float* d_v, int w, int h, int pitchF,
                        float* d_exx, float* d_eyy, float* d_exy, cudaStream_t stream) {
    dim3 block(16,16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    k_compute_strain<<<grid, block, 0, stream>>>(d_u, d_v, w, h, pitchF, d_exx, d_eyy, d_exy);
}