#include "dic_kernels.hpp"
#include <cuda_runtime.h>
#include <cstring>

// Minimal stub: currently fills zeros. Replace implementation to call ONNX/TensorRT/PyTorch.
void deepdic_infer_stub(const uint8_t* d_ref_u8, const uint8_t* d_cur_u8,
                        int w, int h, int pitchBytes,
                        float* d_u_out, float* d_v_out, cudaStream_t stream) {
    int pitchFloats = pitchBytes / sizeof(float);
    size_t n = (size_t)pitchFloats * (size_t)h;
    // set zeros
    cudaMemsetAsync(d_u_out, 0, n * sizeof(float), stream);
    cudaMemsetAsync(d_v_out, 0, n * sizeof(float), stream);
    cudaStreamSynchronize(stream);
}