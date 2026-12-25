#include <cuda_runtime.h>
#include "deepseek_v4/silu_and_mul_masked_post_quant.cuh"
using namespace sglang;

struct alignas(16) Pack8 { bf16x2_t p[4]; };

// W128 gate/up output is [gate:288, up:288, unused:192]. Down input is
// [activated:288, zeros:224]. Each 16-lane group owns one UE8M0 scale.
__global__ void clamp_quant_w128_k512(const Pack8* input, __nv_fp8x2_storage_t* q, float* scales, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 64) return;
    int row = i / 64, col = i % 64;
    float v[8] = {};
    float amax = 1.e-10f;
    if (col < 36) {
        auto gate = input[row * 96 + col];
        auto up = input[row * 96 + 36 + col];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            auto raw = silu_and_mul<true>(to_bf16x2(gate.p[j]),to_bf16x2(up.p[j]),10.f);
            auto r = device::cast<fp32x2_t>(device::cast<bf16x2_t>(raw));
            v[2*j] = r.x;
            v[2*j+1] = r.y;
            amax = fmaxf(amax, fmaxf(fabsf(r.x), fabsf(r.y)));
        }
    }
    #pragma unroll
    for (int step=1; step<16; step*=2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, step, 16));
    unsigned bits = __float_as_uint(amax * (1.f/448.f));
    int e = int(bits >> 23) - 127 + ((bits & 0x7fffff) != 0);
    float inv = __uint_as_float((127-e) << 23);
    if ((i & 15) == 0) scales[i / 16] = col >= 48 ? 1.0f : __uint_as_float((127+e) << 23);
    #pragma unroll
    for (int j=0; j<4; ++j) {
        float2 pair = {v[2*j]*inv, v[2*j+1]*inv};
        q[4*i+j] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
    }
}
extern "C" int run_quant(void* u, void* q, void* s, int rows, void* stream) {
    clamp_quant_w128_k512<<<(rows*64+255)/256,256,0,(cudaStream_t)stream>>>(
        (Pack8*)u, (__nv_fp8x2_storage_t*)q, (float*)s, rows);
    return cudaGetLastError();
}
