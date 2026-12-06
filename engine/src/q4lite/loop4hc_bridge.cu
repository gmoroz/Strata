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

template <bool IncludeAnchor>
cudaError_t launch_bridge(const Loop4HCBridgeWeights& weights, const float* norm_anchor,
                          const Loop4HCBridgeRows& rows, float* scratch, float eps, cudaStream_t stream) {
    constexpr int max_rows = std::numeric_limits<int>::max() / kLoop4HCWidth;
    if (rows.count <= 0 || rows.count > max_rows || rows.history_count < 0 || rows.history_count > kLoop4HCMaxHistory)
        return cudaErrorInvalidValue;

    constexpr int groups = IncludeAnchor ? 2 : 1;
    constexpr int width = groups * kLoop4HCWidth;
    const int streams = rows.count * kLoop4HCStreams;
    auto* mixed = scratch;
    auto* normalized = mixed + static_cast<size_t>(rows.count) * kLoop4HCWidth;
    auto* reduced = normalized + static_cast<size_t>(rows.count) * width;
    // Stream ordering leaves the normalized input dead after A, before B writes the correction.
    auto* correction = normalized;

    attend<<<streams, kThreads, 0, stream>>>(weights.depth, rows, eps, mixed);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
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
