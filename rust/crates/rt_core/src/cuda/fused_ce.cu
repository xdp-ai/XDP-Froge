// Fused online-softmax Cross-Entropy forward + backward kernel for XDP-Forge.
// Computes NLL loss and dLoss/dLogits in a single SRAM pass without allocating
// a full [N, V] log_probs tensor in HBM. Works on SM 7.5+ (T4, A100, L4, H100, H200).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

extern "C" __global__ void fused_ce_fwd_bwd_f32(
    const float* __restrict__ logits,   // [N, V]
    const int64_t* __restrict__ targets,// [N]
    float* __restrict__ losses,         // [N]
    float* __restrict__ grads,          // [N, V]
    int V,
    float inv_n
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_dim = blockDim.x;
    const float* row_logits = logits + (size_t)row * V;
    float* row_grads = grads + (size_t)row * V;
    const int64_t target = targets[row];

    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ float warp_buf[32];

    // Pass 1: online max + sumexp across the vocabulary.
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    for (int col = tid; col < V; col += block_dim) {
        float x = row_logits[col];
        if (x > local_max) {
            local_sum = local_sum * expf(local_max - x) + 1.0f;
            local_max = x;
        } else {
            local_sum += expf(x - local_max);
        }
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    float w_max = warp_reduce_max(local_max);
    if (lane == 0) warp_buf[warp] = w_max;
    __syncthreads();
    if (warp == 0) {
        int num_warps = block_dim >> 5;
        float v = (lane < num_warps) ? warp_buf[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) s_max = v;
    }
    __syncthreads();

    const float row_max = s_max;
    float rescaled = local_sum * expf(local_max - row_max);
    float w_sum = warp_reduce_sum(rescaled);
    if (lane == 0) warp_buf[warp] = w_sum;
    __syncthreads();
    if (warp == 0) {
        int num_warps = block_dim >> 5;
        float v = (lane < num_warps) ? warp_buf[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_sum = v;
    }
    __syncthreads();

    const float row_sum = s_sum;
    const float inv_sum = 1.0f / fmaxf(row_sum, 1e-20f);
    const float log_sum = logf(fmaxf(row_sum, 1e-20f));

    if (tid == 0 && target >= 0 && target < V) {
        losses[row] = (row_max + log_sum - row_logits[target]) * inv_n;
    }

    // Pass 2: write exact fused gradient dLoss/dLogits directly.
    for (int col = tid; col < V; col += block_dim) {
        float p = expf(row_logits[col] - row_max) * inv_sum;
        float g = (col == (int)target) ? (p - 1.0f) : p;
        row_grads[col] = g * inv_n;
    }
}

extern "C" __global__ void fused_ce_fwd_bwd_f16(
    const __half* __restrict__ logits,  // [N, V]
    const int64_t* __restrict__ targets,// [N]
    float* __restrict__ losses,         // [N]
    __half* __restrict__ grads,         // [N, V]
    int V,
    float inv_n
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_dim = blockDim.x;
    const __half* row_logits = logits + (size_t)row * V;
    __half* row_grads = grads + (size_t)row * V;
    const int64_t target = targets[row];

    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ float warp_buf[32];

    float local_max = -INFINITY;
    float local_sum = 0.0f;
    for (int col = tid; col < V; col += block_dim) {
        float x = __half2float(row_logits[col]);
        if (x > local_max) {
            local_sum = local_sum * expf(local_max - x) + 1.0f;
            local_max = x;
        } else {
            local_sum += expf(x - local_max);
        }
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    float w_max = warp_reduce_max(local_max);
    if (lane == 0) warp_buf[warp] = w_max;
    __syncthreads();
    if (warp == 0) {
        int num_warps = block_dim >> 5;
        float v = (lane < num_warps) ? warp_buf[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) s_max = v;
    }
    __syncthreads();

    const float row_max = s_max;
    float rescaled = local_sum * expf(local_max - row_max);
    float w_sum = warp_reduce_sum(rescaled);
    if (lane == 0) warp_buf[warp] = w_sum;
    __syncthreads();
    if (warp == 0) {
        int num_warps = block_dim >> 5;
        float v = (lane < num_warps) ? warp_buf[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_sum = v;
    }
    __syncthreads();

    const float row_sum = s_sum;
    const float inv_sum = 1.0f / fmaxf(row_sum, 1e-20f);
    const float log_sum = logf(fmaxf(row_sum, 1e-20f));

    if (tid == 0 && target >= 0 && target < V) {
        losses[row] = (row_max + log_sum - __half2float(row_logits[target])) * inv_n;
    }

    for (int col = tid; col < V; col += block_dim) {
        float p = expf(__half2float(row_logits[col]) - row_max) * inv_sum;
        float g = (col == (int)target) ? (p - 1.0f) : p;
        row_grads[col] = __float2half(g * inv_n);
    }
}
