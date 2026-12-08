#include "q4_loop4hc.hpp"

#include <cstdio>

namespace strata::q4lite {
namespace {

constexpr auto kReleaseSha256 = "9f0f2f9bed59464da6517f306fb074369ce13741924af9cb97b3595462e99214";
constexpr size_t kProjectionFloats = kLoop4HCWidth * kLoop4HCQuery;
constexpr size_t kHorizonFloats = kLoop4HCStreams * kLoop4HCQuery;
constexpr size_t kHistoryBiasFloats = kLoop4HCMaxHistory * kLoop4HCStreams;

bool cuda_ok(cudaError_t status, const char* operation, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("loop4hc: ") + operation + ": " + cudaGetErrorString(status);
    return false;
}

Loop4HCBridgeRows bridge_rows(const float* anchor, float* h, int rows, float* const* history, int pass) {
    Loop4HCBridgeRows batch{anchor, {}, h, rows, pass};
    for (int p = 0; p < pass; ++p) batch.history[p] = history[p];
    return batch;
}

}  // namespace

Loop4HCRuntime::~Loop4HCRuntime() {
    if (arena_) cudaFree(arena_);
    for (auto* weight : device_weights_) cudaFree(weight);
}

bool Loop4HCRuntime::load(const std::filesystem::path& weights, const Q4Cfg& cfg, int passes, int max_tokens, bool uniform, std::string& err) {
    if (passes < 1 || passes > kLoop4HCMaxPasses) {
        err = "loop4hc: --loop-passes must be 1.." + std::to_string(kLoop4HCMaxPasses);
        return false;
    }
    if (cfg.D != kLoop4HCHidden || cfg.hc != kLoop4HCStreams || cfg.n_layers != kLoop4HCLayers) {
        err = "loop4hc: expected Qwen4-35B-A3B model geometry";
        return false;
    }
    auto json = weights;
    json.replace_extension(".json");
    Loop4HCSidecar sidecar;
    if (!sidecar.load(weights, json, kReleaseSha256, err)) return false;
    config_ = sidecar.config();
    passes_ = passes;
    if (passes_ > 1) {
        if (!allocate_rows(max_tokens, err) || !upload_bridge(sidecar, "workspace_entry.", true, entry_, err)) return false;
        for (int i = 0; i < kLoop4HCMixerCount; ++i) {
            const auto prefix = "cross_pass_mixers." + std::to_string(config_.mixer_layers[i]) + ".";
            if (!upload_bridge(sidecar, prefix, false, mixers_[i], err)) return false;
        }
    }
    std::string layers;
    for (int layer : config_.mixer_layers) {
        if (!layers.empty()) layers += ',';
        layers += std::to_string(layer);
    }
    std::fprintf(stderr, "loop4hc: T=%d core [%d,%d) mixers %s%s\n", passes_, core_start(), core_end(),
                 layers.c_str(), passes_ == 1 ? " (validated; bridges off)" : uniform ? " (uniform)" : " (prompt-split)");
    return true;
}

bool Loop4HCRuntime::allocate_rows(int max_tokens, std::string& err) {
    const size_t stride = static_cast<size_t>(max_tokens) * kLoop4HCWidth;
    const size_t state_floats = stride * (1 + (passes_ - 1) * (1 + kLoop4HCMixerCount));
    const size_t bytes = (state_floats + loop4hc_workspace_scratch_floats(max_tokens)) * sizeof(float);
    if (!cuda_ok(cudaMalloc(&arena_, bytes), "bridge arena allocation", err)) return false;
    anchor_ = arena_;
    scratch_ = arena_ + state_floats;
    auto* history = anchor_ + stride;
    for (int p = 0; p < passes_ - 1; ++p) {
        exits_[p] = history;
        history += stride;
        for (auto& layer_taps : taps_) {
            layer_taps[p] = history;
            history += stride;
        }
    }
    return true;
}

bool Loop4HCRuntime::upload(const float* host, size_t count, const float*& device, std::string& err) {
    float* buffer = nullptr;
    const size_t bytes = count * sizeof(float);
    if (!cuda_ok(cudaMalloc(&buffer, bytes), "bridge weights allocation", err)) return false;
    device_weights_.push_back(buffer);
    device = buffer;
    return cuda_ok(cudaMemcpy(buffer, host, bytes, cudaMemcpyHostToDevice), "bridge weights upload", err);
}

bool Loop4HCRuntime::upload_bridge(const Loop4HCSidecar& sidecar, const std::string& prefix, bool workspace,
                                   Bridge& bridge, std::string& err) {
    auto tensor = [&](const char* name, size_t count, const float*& device) {
        return upload(sidecar.tensor(prefix + name), count, device, err);
    };
    auto tensor_transposed = [&](const char* name, const float*& device) {
        const auto* source = sidecar.tensor(prefix + name);
        std::vector<float> transposed(kProjectionFloats);
        for (int stream = 0; stream < kLoop4HCStreams; ++stream)
            for (int query = 0; query < kLoop4HCQuery; ++query)
                for (int hidden = 0; hidden < kLoop4HCHidden; ++hidden)
                    transposed[(static_cast<size_t>(stream) * kLoop4HCQuery + query) * kLoop4HCHidden + hidden] =
                        source[(static_cast<size_t>(stream) * kLoop4HCHidden + hidden) * kLoop4HCQuery + query];
        return upload(transposed.data(), transposed.size(), device, err);
    };
    Loop4HCBridgeWeights shared{};
    const size_t low_rank = kLoop4HCRank * kLoop4HCWidth;
    if (!tensor("q_proj", kProjectionFloats, shared.depth.query) ||
        !tensor("k_proj", kProjectionFloats, shared.depth.key) ||
        !tensor_transposed("k_proj", shared.depth.key_transposed) ||
        !tensor(workspace ? "anchor_logit_bias" : "self_logit_bias", kLoop4HCStreams, shared.depth.anchor_bias) ||
        !tensor("slot_bias", kHistoryBiasFloats, shared.depth.history_bias) ||
        !tensor(workspace ? "norm_s.weight" : "norm.weight", kLoop4HCWidth, shared.norm_mixed) ||
        !tensor(workspace ? "entry_a" : "mix_a", workspace ? 2 * low_rank : low_rank, shared.down) ||
        !tensor(workspace ? "entry_b" : "mix_b", low_rank, shared.up) ||
        (workspace && !tensor("norm_a.weight", kLoop4HCWidth, bridge.norm_anchor))) return false;

    for (int p = 1; p < passes_; ++p) {
        const Loop4HCHorizon horizon{p - 1, passes_ - 1 - p};
        const auto query = sidecar.query_horizon(prefix, horizon);
        const auto attention = sidecar.fold_gate(prefix + (workspace ? "g_open" : "g_state"), horizon);
        const auto correction = sidecar.fold_gate(prefix + (workspace ? "g_mix" : "gamma"), horizon);
        auto& weights = bridge.weights[p - 1];
        weights = shared;
        if (!upload(query.data(), kHorizonFloats, weights.depth.horizon, err) ||
            !upload(attention.data(), kLoop4HCWidth, weights.attention_gate, err) ||
            !upload(correction.data(), kLoop4HCWidth, weights.correction_gate, err)) return false;
    }
    return true;
}

bool Loop4HCRuntime::enter(int pass, float* h, int rows, cudaStream_t stream, std::string& err) const {
    const auto batch = bridge_rows(anchor_, h, rows, exits_.data(), pass);
    const auto status = launch_loop4hc_workspace(entry_.weights[pass - 1], entry_.norm_anchor, batch, scratch_, config_.rms_eps, stream);
    return cuda_ok(status, "workspace entry", err);
}

bool Loop4HCRuntime::mix_exit(int mixer, int pass, float* h, int rows, cudaStream_t stream, std::string& err) const {
    const auto batch = bridge_rows(h, h, rows, taps_[mixer].data(), pass);
    const auto status = launch_loop4hc_mixer(mixers_[mixer].weights[pass - 1], batch, scratch_, config_.rms_eps, stream);
    return cuda_ok(status, "cross-pass mixer", err);
}

bool Loop4HCRuntime::save(float* dst, const float* h, int rows, cudaStream_t stream, std::string& err) {
    const size_t bytes = static_cast<size_t>(rows) * kLoop4HCWidth * sizeof(float);
    return cuda_ok(cudaMemcpyAsync(dst, h, bytes, cudaMemcpyDeviceToDevice, stream), "save bridge history", err);
}

}  // namespace strata::q4lite
