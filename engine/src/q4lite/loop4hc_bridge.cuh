#pragma once

#include "loop4hc_workspace.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

namespace strata::q4lite::loop4hc_device {

inline constexpr int kThreads = 256;
inline constexpr int kWarp = 32;
inline constexpr int kWarps = kThreads / kWarp;
inline constexpr int kCandidates = 1 + kLoop4HCMaxHistory;
using BlockSum = cub::BlockReduce<float, kThreads>;

struct ReductionScratch {
    BlockSum::TempStorage cub;
    float broadcast;
};

__device__ inline float block_sum(float partial, ReductionScratch& scratch) {
    const float sum = BlockSum(scratch.cub).Sum(partial);
    if (threadIdx.x == 0) scratch.broadcast = sum;
    __syncthreads();
    const float shared_sum = scratch.broadcast;
    __syncthreads();
    return shared_sum;
}

/// The RMS of one scaled HC stream, with epsilon added after the mean square.
__device__ inline float stream_rms(const float* stream, float scale, float eps, ReductionScratch& scratch) {
    float squares = 0.f;
    for (int i = threadIdx.x; i < kLoop4HCHidden; i += kThreads) {
        const float value = stream[i] * scale;
        squares += value * value;
    }
    return sqrtf(block_sum(squares, scratch) / kLoop4HCHidden + eps);
}

/// Scale one HC stream to the reference RMS, including epsilon in both RMS values.
__device__ inline float rms_match_scale(const float* source, float reference_rms, float eps,
                                       ReductionScratch& scratch) {
    return reference_rms / stream_rms(source, 1.f, eps, scratch);
}

struct DepthScratch {
    ReductionScratch reduction;
    float projected[kThreads];
    float query[kLoop4HCQuery];
    float logits[kCandidates];
};

/// Project one normalized stream. Adjacent lanes read adjacent query columns.
__device__ inline float project(const float* stream, const float* matrix, float scale, float rms,
                                DepthScratch& scratch) {
    constexpr int stride = kThreads / kLoop4HCQuery;
    const int column = threadIdx.x % kLoop4HCQuery;
    const int shard = threadIdx.x / kLoop4HCQuery;
    float partial = 0.f;
    for (int i = shard; i < kLoop4HCHidden; i += stride)
        partial += ((stream[i] * scale) / rms) * matrix[i * kLoop4HCQuery + column];
    scratch.projected[threadIdx.x] = partial;
    __syncthreads();
    float projection = 0.f;
    if (shard == 0) {
        for (int i = 0; i < stride; ++i) projection += scratch.projected[i * kLoop4HCQuery + column];
    }
    __syncthreads();
    return projection;
}

__device__ inline void softmax(float* logits, int count) {
    float maximum = logits[0];
    for (int i = 1; i < count; ++i) maximum = fmaxf(maximum, logits[i]);
    float denominator = 0.f;
    for (int i = 0; i < count; ++i) {
        logits[i] = expf(logits[i] - maximum);
        denominator += logits[i];
    }
    for (int i = 0; i < count; ++i) logits[i] /= denominator;
}

/// One CTA per token and HC stream: depth-attention over anchor and RMS-matched history.
__device__ inline void depth_attention(const Loop4HCDepthWeights& weights, const Loop4HCBridgeRows& rows,
                                       size_t offset, int hc, float eps, float* mixed, DepthScratch& scratch) {
    constexpr int matrix_width = kLoop4HCHidden * kLoop4HCQuery;
    const float* anchor = rows.anchor + offset;
    const float anchor_rms = stream_rms(anchor, 1.f, eps, scratch.reduction);
    const float query = project(anchor, weights.query + hc * matrix_width, 1.f, anchor_rms, scratch);
    if (threadIdx.x < kLoop4HCQuery)
        scratch.query[threadIdx.x] = query + weights.horizon[hc * kLoop4HCQuery + threadIdx.x];
    __syncthreads();

    const int count = 1 + rows.history_count;
    float scales[kCandidates];
    for (int slot = 0; slot < count; ++slot) {
        const float* candidate = slot == 0 ? anchor : rows.history[slot - 1] + offset;
        scales[slot] = slot == 0 ? 1.f : rms_match_scale(candidate, anchor_rms, eps, scratch.reduction);
        const float rms = slot == 0 ? anchor_rms : stream_rms(candidate, scales[slot], eps, scratch.reduction);
        const float key = project(candidate, weights.key + hc * matrix_width, scales[slot], rms, scratch);
        const float product = threadIdx.x < kLoop4HCQuery ? scratch.query[threadIdx.x] * key : 0.f;
        const float score = block_sum(product, scratch.reduction);
        if (threadIdx.x == 0) {
            const float bias = slot == 0 ? weights.anchor_bias[hc] : weights.history_bias[(slot - 1) * kLoop4HCStreams + hc];
            scratch.logits[slot] = score * rsqrtf(static_cast<float>(kLoop4HCQuery)) + bias;
        }
    }
    if (threadIdx.x == 0) softmax(scratch.logits, count);
    __syncthreads();
    for (int i = threadIdx.x; i < kLoop4HCHidden; i += kThreads) {
        float value = scratch.logits[0] * anchor[i];
        for (int slot = 1; slot < count; ++slot) {
            const float matched = rows.history[slot - 1][offset + i] * scales[slot];
            value += scratch.logits[slot] * matched;
        }
        mixed[offset + i] = value;
    }
}

/// One CTA per stream for one-plus RMSNorm before the low-rank projection.
__device__ inline void normalize(const float* input, const float* weight, float* output,
                                 float eps, ReductionScratch& scratch) {
    const float scale = 1.f / stream_rms(input, 1.f, eps, scratch);
    for (int i = threadIdx.x; i < kLoop4HCHidden; i += kThreads)
        output[i] = input[i] * scale * (1.f + weight[i]);
}

/// One CTA per row of A in the checkpoint layout [rank, input width].
__device__ inline float low_rank_down(const float* input, const float* weight_row, int width,
                                      ReductionScratch& scratch) {
    float partial = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) partial += input[i] * weight_row[i];
    return block_sum(partial, scratch);
}

/// One warp per row of B in the checkpoint layout [output width, rank]. Valid in lane 0.
__device__ inline float low_rank_up(const float* reduced, const float* weight_row, int lane) {
    float partial = 0.f;
    for (int i = lane; i < kLoop4HCRank; i += kWarp) partial += reduced[i] * weight_row[i];
    for (int shift = kWarp / 2; shift > 0; shift /= 2)
        partial += __shfl_down_sync(0xffffffffu, partial, shift);
    return partial;
}

}  // namespace strata::q4lite::loop4hc_device
