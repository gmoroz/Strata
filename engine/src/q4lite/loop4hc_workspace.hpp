#pragma once

#include "loop4hc_sidecar.hpp"

#include <cuda_runtime_api.h>

namespace strata::q4lite {

struct Loop4HCDepthWeights {
    const float* query;         // [stream, hidden, query]
    const float* key;           // [stream, hidden, query]
    const float* key_transposed; // [stream, query, hidden], decode fast path
    const float* horizon;       // [stream, query], pass + remaining
    const float* anchor_bias;   // [stream]
    const float* history_bias;  // [previous pass, stream]
};

struct Loop4HCBridgeWeights {
    Loop4HCDepthWeights depth;
    const float* norm_mixed;     // [stream, hidden], raw one-plus norm parameter
    const float* down;          // [rank, normalized input width]
    const float* up;            // [hc * hidden, rank]
    const float* attention_gate; // [stream, hidden], folded tanh gate
    const float* correction_gate;
};

struct Loop4HCBridgeRows {
    const float* anchor;
    const float* history[kLoop4HCMaxHistory];  // Oldest to newest; one buffer per pass.
    float* output;
    int count;
    int history_count;
};

/// Return the number of floats used by the decode depth-attention scratch.
constexpr size_t loop4hc_depth_attention_scratch_floats(size_t rows) {
    constexpr size_t candidates = 1 + kLoop4HCMaxHistory;
    return (rows < 4 ? rows : 4) *
           (2 * kLoop4HCStreams * candidates + kLoop4HCStreams * kLoop4HCQuery + kLoop4HCWidth);
}

/// Return the number of floats of caller-owned scratch for a workspace entry batch.
constexpr size_t loop4hc_workspace_scratch_floats(size_t rows) {
    return rows * (3 * kLoop4HCWidth + kLoop4HCRank) + loop4hc_depth_attention_scratch_floats(rows);
}

/// Enqueue the FP32 workspace entry. All buffers are device pointers; rows in each
/// state are contiguous [token, stream, hidden]. Output may equal anchor.
/// Return the launch status without synchronizing or allocating on the stream.
cudaError_t launch_loop4hc_workspace(const Loop4HCBridgeWeights& weights, const float* norm_anchor,
                                    const Loop4HCBridgeRows& rows, float* scratch, float eps, cudaStream_t stream);

/// Число float в scratch для batch моста mixer; память принадлежит вызывающему коду.
constexpr size_t loop4hc_mixer_scratch_floats(size_t rows) {
    return rows * (2 * kLoop4HCWidth + kLoop4HCRank) + loop4hc_depth_attention_scratch_floats(rows);
}

/// Поставить FP32 mixer в stream: anchor и история содержат [token, stream, hidden].
/// Выход может совпадать с anchor; возвращается статус запуска без синхронизации.
cudaError_t launch_loop4hc_mixer(const Loop4HCBridgeWeights& weights, const Loop4HCBridgeRows& rows,
                                float* scratch, float eps, cudaStream_t stream);

}  // namespace strata::q4lite
