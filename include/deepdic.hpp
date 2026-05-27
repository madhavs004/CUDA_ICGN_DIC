#ifndef DEEPDIC_HPP
#define DEEPDIC_HPP


extern "C" {
void deepdic_infer_stub(const uint8_t* d_ref_u8, const uint8_t* d_cur_u8,
                        int w, int h, int pitchBytes,
                        float* d_u_out, float* d_v_out, cudaStream_t stream = 0);
}
#endif