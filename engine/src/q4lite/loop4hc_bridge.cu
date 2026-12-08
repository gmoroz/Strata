#include "loop4hc_bridge.cuh"

#include <limits>

namespace strata::q4lite {
namespace {

using namespace loop4hc_device;
static_assert(kThreads % kLoop4HCQuery == 0 && kLoop4HCWidth % kWarps == 0);

__global__ void attend(Loop4HCDepthWeights weights, Loop4HCBridgeRows rows, float eps, float* mixed) {
    __shared__ DepthScratch scratch;
    const size_t offset = static_cast<size_t>(blockIdx.x) * kLoop4HCHidden;
    const int hc = blockIdx.x % kLoop4HCStreams;
    depth_attention(weights, rows, offset, hc, eps, mixed, scratch);
}

template <bool IncludeAnchor>
__global__ void normalize_streams(const float* mixed, const float* anchor, const float* norm_mixed,
                                  const float* norm_anchor, float eps, float* normalized) {
    __shared__ ReductionScratch scratch;
    constexpr int groups = IncludeAnchor ? 2 : 1;
    const int row = blockIdx.x / (groups * kLoop4HCStreams);
    const int hc = blockIdx.x % kLoop4HCStreams;
    const bool anchor_group = IncludeAnchor && (blockIdx.x / kLoop4HCStreams) % groups != 0;
    const size_t offset = static_cast<size_t>(row) * kLoop4HCWidth + hc * kLoop4HCHidden;
    const auto* input = anchor_group ? anchor : mixed;
    const auto* norm = anchor_group ? norm_anchor : norm_mixed;
    normalize(input + offset, norm + hc * kLoop4HCHidden,
              normalized + static_cast<size_t>(blockIdx.x) * kLoop4HCHidden, eps, scratch);
}

__global__ void project_down(const float* normalized, const float* weights, int width, float* reduced) {
    __shared__ ReductionScratch scratch;
    const size_t row = blockIdx.x / kLoop4HCRank;
    const int rank_row = blockIdx.x % kLoop4HCRank;
    const float value = low_rank_down(normalized + row * width, weights + rank_row * width, width, scratch);
    if (threadIdx.x == 0) reduced[blockIdx.x] = value;
}

__global__ void project_up(const float* reduced, const float* weights, float* correction) {
    const size_t element = static_cast<size_t>(blockIdx.x) * kWarps + threadIdx.x / kWarp;
    const size_t row = element / kLoop4HCWidth;
    const int column = element % kLoop4HCWidth;
    const int lane = threadIdx.x % kWarp;
    const float value = low_rank_up(reduced + row * kLoop4HCRank, weights + column * kLoop4HCRank, lane);
    if (lane == 0) correction[element] = value;
}

__global__ void combine(Loop4HCBridgeRows rows, const float* mixed, const float* correction,
                        const float* attention_gate, const float* correction_gate, float eps) {
    __shared__ ReductionScratch scratch;
    const size_t offset = static_cast<size_t>(blockIdx.x) * kLoop4HCHidden;
    const int weight_offset = (blockIdx.x % kLoop4HCStreams) * kLoop4HCHidden;
    const auto* anchor = rows.anchor + offset;
    const float anchor_rms = stream_rms(anchor, 1.f, eps, scratch);
    const float scale = rms_match_scale(correction + offset, anchor_rms, eps, scratch);
    for (int i = threadIdx.x; i < kLoop4HCHidden; i += kThreads) {
        const float base = anchor[i];
        const float matched = correction[offset + i] * scale;
        rows.output[offset + i] = base + attention_gate[weight_offset + i] * (mixed[offset + i] - base)
                                     + correction_gate[weight_offset + i] * matched;
    }
}

constexpr int kFastMaxRows = 4;

__device__ inline size_t fast_depth_offset(int row, int stream) {
    return (static_cast<size_t>(row) * kLoop4HCStreams + stream) * kLoop4HCHidden;
}

__device__ inline const float* fast_candidate(const Loop4HCBridgeRows& rows, int row, int stream, int slot) {
    return (slot == 0 ? rows.anchor : rows.history[slot - 1]) + fast_depth_offset(row, stream);
}

__global__ void fast_stats(Loop4HCBridgeRows rows, float eps, float* wu, float* ws) {
    __shared__ float reduction[kCandidates * kThreads];
    const int stream = blockIdx.x;
    const int row = blockIdx.y;
    const int thread = threadIdx.x;
    const int count = rows.history_count + 1;
    float squares[kCandidates] = {};
    for (int hidden = thread; hidden < kLoop4HCHidden; hidden += kThreads) {
        for (int slot = 0; slot < count; ++slot) {
            const float value = fast_candidate(rows, row, stream, slot)[hidden];
            squares[slot] += value * value;
        }
    }
    for (int slot = 0; slot < kCandidates; ++slot) reduction[slot * kThreads + thread] = squares[slot];
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (thread < stride)
            for (int slot = 0; slot < kCandidates; ++slot)
                reduction[slot * kThreads + thread] += reduction[slot * kThreads + thread + stride];
        __syncthreads();
    }
    if (thread == 0) {
        const size_t base = (static_cast<size_t>(row) * kLoop4HCStreams + stream) * kCandidates;
        const float anchor_mean = reduction[0] / kLoop4HCHidden;
        const float anchor_rms = sqrtf(anchor_mean + eps);
        for (int slot = 0; slot < count; ++slot) {
            const float mean = reduction[slot * kThreads] / kLoop4HCHidden;
            const float scale = slot == 0 ? 1.f : anchor_rms / sqrtf(mean + eps);
            wu[base + slot] = scale * rsqrtf(scale * scale * mean + eps);
            ws[base + slot] = scale;
        }
    }
}

template <int Rows>
__global__ void fast_query(Loop4HCDepthWeights weights, Loop4HCBridgeRows rows, const float* wu, float* query) {
    __shared__ float base[Rows * kLoop4HCHidden];
    __shared__ float partial[kWarps * Rows * kLoop4HCQuery];
    const int stream = blockIdx.x;
    const int query_column = blockIdx.y * kWarps + threadIdx.x % kWarps;
    const int part = threadIdx.x / kWarps;
    const int lane = threadIdx.x % kWarps;
    for (int index = threadIdx.x; index < Rows * kLoop4HCHidden; index += kWarps * (kThreads / kLoop4HCQuery))
        base[index] = rows.anchor[static_cast<size_t>(index / kLoop4HCHidden) * kLoop4HCWidth +
                                  stream * kLoop4HCHidden + index % kLoop4HCHidden];
    __syncthreads();
    float values[Rows] = {};
    const float* matrix = weights.query + static_cast<size_t>(stream) * kLoop4HCHidden * kLoop4HCQuery + query_column;
    for (int first = part; first < kLoop4HCHidden; first += (kThreads / kLoop4HCQuery) * 16) {
        float loaded[16];
        for (int ahead = 0; ahead < 16; ++ahead)
            loaded[ahead] = matrix[static_cast<size_t>(first + ahead * (kThreads / kLoop4HCQuery)) * kLoop4HCQuery];
        for (int ahead = 0; ahead < 16; ++ahead) {
            const int hidden = first + ahead * (kThreads / kLoop4HCQuery);
            for (int row = 0; row < Rows; ++row) values[row] += base[row * kLoop4HCHidden + hidden] * loaded[ahead];
        }
    }
    for (int row = 0; row < Rows; ++row) partial[(part * Rows + row) * kLoop4HCQuery + lane] = values[row];
    __syncthreads();
    if (part == 0) {
        for (int row = 0; row < Rows; ++row) {
            float value = 0.f;
            for (int piece = 0; piece < kThreads / kLoop4HCQuery; ++piece)
                value += partial[(piece * Rows + row) * kLoop4HCQuery + lane];
            const size_t index = (static_cast<size_t>(row) * kLoop4HCStreams + stream) * kCandidates;
            query[(static_cast<size_t>(row) * kLoop4HCStreams + stream) * kLoop4HCQuery + blockIdx.y * kWarps + lane] =
                value * wu[index] + weights.horizon[stream * kLoop4HCQuery + blockIdx.y * kWarps + lane];
        }
    }
}

// The key projection is stored transposed by the runtime so adjacent threads read adjacent hidden values.
template <int Rows>
__global__ void fast_key(Loop4HCDepthWeights weights, const float* query, float* key_projection) {
    __shared__ float queries[Rows * kLoop4HCQuery];
    const int stream = blockIdx.x;
    const int hidden = blockIdx.y * kThreads + threadIdx.x;
    for (int index = threadIdx.x; index < Rows * kLoop4HCQuery; index += kThreads)
        queries[index] = query[(static_cast<size_t>(index / kLoop4HCQuery) * kLoop4HCStreams + stream) * kLoop4HCQuery + index % kLoop4HCQuery];
    __syncthreads();
    if (hidden >= kLoop4HCHidden) return;
    const float* matrix = weights.key_transposed != nullptr
                              ? weights.key_transposed + static_cast<size_t>(stream) * kLoop4HCQuery * kLoop4HCHidden + hidden
                              : weights.key + static_cast<size_t>(stream) * kLoop4HCHidden * kLoop4HCQuery + hidden * kLoop4HCQuery;
    float values[Rows] = {};
    for (int column = 0; column < kLoop4HCQuery; ++column) {
        const float weight = weights.key_transposed != nullptr ? matrix[static_cast<size_t>(column) * kLoop4HCHidden]
                                                                : matrix[column];
        for (int row = 0; row < Rows; ++row) values[row] += weight * queries[row * kLoop4HCQuery + column];
    }
    for (int row = 0; row < Rows; ++row)
        key_projection[static_cast<size_t>(row) * kLoop4HCWidth + stream * kLoop4HCHidden + hidden] = values[row];
}

__global__ void fast_mix(Loop4HCDepthWeights weights, Loop4HCBridgeRows rows, const float* wu,
                         const float* ws, const float* key_projection, float* mixed) {
    __shared__ float reduction[kCandidates * kThreads];
    __shared__ float scales[kCandidates];
    const int stream = blockIdx.x;
    const int row = blockIdx.y;
    const int thread = threadIdx.x;
    const int count = rows.history_count + 1;
    float logits[kCandidates] = {};
    for (int hidden = thread; hidden < kLoop4HCHidden; hidden += kThreads) {
        const float projection = key_projection[static_cast<size_t>(row) * kLoop4HCWidth + stream * kLoop4HCHidden + hidden];
        for (int slot = 0; slot < count; ++slot)
            logits[slot] += fast_candidate(rows, row, stream, slot)[hidden] * projection;
    }
    for (int slot = 0; slot < kCandidates; ++slot) reduction[slot * kThreads + thread] = logits[slot];
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (thread < stride)
            for (int slot = 0; slot < kCandidates; ++slot)
                reduction[slot * kThreads + thread] += reduction[slot * kThreads + thread + stride];
        __syncthreads();
    }
    if (thread == 0) {
        const size_t base = (static_cast<size_t>(row) * kLoop4HCStreams + stream) * kCandidates;
        float values[kCandidates];
        float maximum = -3.402823466e+38f;
        for (int slot = 0; slot < count; ++slot) {
            const float bias = slot == 0 ? weights.anchor_bias[stream]
                                         : weights.history_bias[(slot - 1) * kLoop4HCStreams + stream];
            values[slot] = reduction[slot * kThreads] * wu[base + slot] * rsqrtf(static_cast<float>(kLoop4HCQuery)) + bias;
            maximum = fmaxf(maximum, values[slot]);
        }
        float denominator = 0.f;
        for (int slot = 0; slot < count; ++slot) {
            values[slot] = expf(values[slot] - maximum);
            denominator += values[slot];
        }
        for (int slot = 0; slot < count; ++slot) scales[slot] = ws[base + slot] * values[slot] / denominator;
    }
    __syncthreads();
    for (int hidden = thread; hidden < kLoop4HCHidden; hidden += kThreads) {
        float value = 0.f;
        for (int slot = 0; slot < count; ++slot) value += scales[slot] * fast_candidate(rows, row, stream, slot)[hidden];
        mixed[static_cast<size_t>(row) * kLoop4HCWidth + stream * kLoop4HCHidden + hidden] = value;
    }
}

template <int Rows>
cudaError_t launch_fast_depth(const Loop4HCBridgeWeights& weights, const Loop4HCBridgeRows& rows, float eps,
                              float* depth_scratch, float* mixed, cudaStream_t stream) {
    const size_t stats_count = static_cast<size_t>(rows.count) * kLoop4HCStreams * kCandidates;
    auto* wu = depth_scratch;
    auto* ws = wu + stats_count;
    auto* query = ws + stats_count;
    auto* key_projection = query + static_cast<size_t>(rows.count) * kLoop4HCStreams * kLoop4HCQuery;
    fast_stats<<<dim3(kLoop4HCStreams, rows.count), kThreads, 0, stream>>>(rows, eps, wu, ws);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    fast_query<Rows><<<dim3(kLoop4HCStreams, kLoop4HCQuery / kWarps), kWarps * (kThreads / kLoop4HCQuery), 0, stream>>>(
        weights.depth, rows, wu, query);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    fast_key<Rows><<<dim3(kLoop4HCStreams, kLoop4HCHidden / kThreads), kThreads, 0, stream>>>(
        weights.depth, query, key_projection);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    fast_mix<<<dim3(kLoop4HCStreams, rows.count), kThreads, 0, stream>>>(weights.depth, rows, wu, ws, key_projection, mixed);
    return cudaGetLastError();
}

template <bool IncludeAnchor>
cudaError_t launch_bridge(const Loop4HCBridgeWeights& weights, const float* norm_anchor,
                          const Loop4HCBridgeRows& rows, float* scratch, float eps, cudaStream_t stream) {
    constexpr int max_rows = std::numeric_limits<int>::max() / kLoop4HCWidth;
    if (rows.count <= 0 || rows.count > max_rows || rows.history_count < 0 || rows.history_count > kLoop4HCMaxHistory)
        return cudaErrorInvalidValue;

    constexpr int groups = IncludeAnchor ? 2 : 1;
    constexpr int width = groups * kLoop4HCWidth;
    const int streams = rows.count * kLoop4HCStreams;
    auto* mixed = scratch + (rows.count <= kFastMaxRows ? loop4hc_depth_attention_scratch_floats(rows.count) : 0);
    auto* normalized = mixed + static_cast<size_t>(rows.count) * kLoop4HCWidth;
    auto* reduced = normalized + static_cast<size_t>(rows.count) * width;
    // Stream ordering leaves the normalized input dead after A, before B writes the correction.
    auto* correction = normalized;

    if (rows.count <= kFastMaxRows) {
        cudaError_t status = cudaSuccess;
        switch (rows.count) {
            case 1: status = launch_fast_depth<1>(weights, rows, eps, scratch, mixed, stream); break;
            case 2: status = launch_fast_depth<2>(weights, rows, eps, scratch, mixed, stream); break;
            case 3: status = launch_fast_depth<3>(weights, rows, eps, scratch, mixed, stream); break;
            default: status = launch_fast_depth<4>(weights, rows, eps, scratch, mixed, stream); break;
        }
        if (status != cudaSuccess) return status;
    } else {
        attend<<<streams, kThreads, 0, stream>>>(weights.depth, rows, eps, mixed);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    }
    normalize_streams<IncludeAnchor><<<streams * groups, kThreads, 0, stream>>>(
        mixed, rows.anchor, weights.norm_mixed, norm_anchor, eps, normalized);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    project_down<<<rows.count * kLoop4HCRank, kThreads, 0, stream>>>(normalized, weights.down, width, reduced);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    project_up<<<rows.count * kLoop4HCWidth / kWarps, kThreads, 0, stream>>>(reduced, weights.up, correction);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    combine<<<streams, kThreads, 0, stream>>>(rows, mixed, correction, weights.attention_gate, weights.correction_gate, eps);
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_loop4hc_workspace(const Loop4HCBridgeWeights& weights, const float* norm_anchor,
                                    const Loop4HCBridgeRows& rows, float* scratch, float eps, cudaStream_t stream) {
    return launch_bridge<true>(weights, norm_anchor, rows, scratch, eps, stream);
}

cudaError_t launch_loop4hc_mixer(const Loop4HCBridgeWeights& weights, const Loop4HCBridgeRows& rows,
                                float* scratch, float eps, cudaStream_t stream) {
    return launch_bridge<false>(weights, nullptr, rows, scratch, eps, stream);
}

}  // namespace strata::q4lite
