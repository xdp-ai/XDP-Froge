// Fused RMSNorm forward kernel for XDP-Forge.
// Computes y = x * rsqrt(mean(x^2) + eps) * weight in a single HBM pass.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float warp_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

extern "C" __global__ void fused_rmsnorm_f32(
    const float* __restrict__ x,      // [N, D]
    const float* __restrict__ weight, // [D]
    float* __restrict__ out,          // [N, D]
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_dim = blockDim.x;
    const float* row_x = x + (size_t)row * D;
    float* row_out = out + (size_t)row * D;

    __shared__ float s_inv_rms;
    __shared__ float warp_buf[32];

    float sum_sq = 0.0f;
    for (int col = tid; col < D; col += block_dim) {
        float v = row_x[col];
        sum_sq += v * v;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    float w_sum = warp_sum(sum_sq);
    if (lane == 0) warp_buf[warp] = w_sum;
    __syncthreads();
    if (warp == 0) {
        int num_warps = block_dim >> 5;
        float v = (lane < num_warps) ? warp_buf[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_inv_rms = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int col = tid; col < D; col += block_dim) {
        row_out[col] = row_x[col] * inv_rms * weight[col];
    }
}

extern "C" __global__ void fused_rmsnorm_f16(
    const __half* __restrict__ x,      // [N, D]
    const __half* __restrict__ weight, // [D]
    __half* __restrict__ out,          // [N, D]
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_dim = blockDim.x;
    const __half* row_x = x + (size_t)row * D;
    __half* row_out = out + (size_t)row * D;

    __shared__ float s_inv_rms;
    __shared__ float warp_buf[32];

    float sum_sq = 0.0f;
    for (int col = tid; col < D; col += block_dim) {
        float v = __half2float(row_x[col]);
        sum_sq += v * v;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    float w_sum = warp_sum(sum_sq);
    if (lane == 0) warp_buf[warp] = w_sum;
    __syncthreads();
    if (warp == 0) {
        int num_warps = block_dim >> 5;
        float v = (lane < num_warps) ? warp_buf[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_inv_rms = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int col = tid; col < D; col += block_dim) {
        float y = __half2float(row_x[col]) * inv_rms * __half2float(weight[col]);
        row_out[col] = __float2half(y);
    }
}
