#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace strata::q4lite {

inline constexpr int kLoop4HCLayers = 40;
inline constexpr int kLoop4HCStreams = 4;
inline constexpr int kLoop4HCHidden = 2048;
inline constexpr int kLoop4HCWidth = kLoop4HCStreams * kLoop4HCHidden;
inline constexpr int kLoop4HCQuery = 64;
inline constexpr int kLoop4HCRank = 128;
inline constexpr int kLoop4HCMaxPasses = 4;
inline constexpr int kLoop4HCMaxHistory = kLoop4HCMaxPasses - 1;
inline constexpr int kLoop4HCMixerCount = 4;

struct Loop4HCConfig {
    int core_start = 0;
    int core_end = 0;
    float rms_eps = 0;
    std::vector<int> mixer_layers;
};

struct Loop4HCHorizon {
    int pass_index;  // Zero-based extra pass: index 0 is recurrent pass 1.
    int remaining;
};

class Loop4HCSidecar {
public:
    /// Check the FP32 file against a trusted lowercase SHA-256 and the v3.0 zero-LoRA schema.
    /// On failure, return false with a diagnostic and leave the previous checkpoint intact.
    bool load(const std::filesystem::path& weights, const std::filesystem::path& json,
              std::string_view expected_sha256, std::string& err);

    /// Return the validated configuration, including the half-open core range.
    const Loop4HCConfig& config() const { return config_; }
    /// Return the number of named FP32 tensors in the loaded file.
    size_t tensor_count() const { return offsets_.size(); }
    /// Return the row-major FP32 contents of a tensor in the schema (throws for an unknown name).
    const float* tensor(const std::string& name) const { return weights_.data() + offsets_.at(name); }
    /// Sum the pass and remaining query embeddings for a bridge prefix (with trailing dot).
    std::vector<float> query_horizon(const std::string& prefix, Loop4HCHorizon horizon) const;
    /// Fold tanh(base + pass + remaining) for a fully qualified gate stem (e.g. workspace_entry.g_open).
    std::vector<float> fold_gate(const std::string& stem, Loop4HCHorizon horizon) const;

private:
    Loop4HCConfig config_;
    std::map<std::string, size_t> offsets_;
    std::vector<float> weights_;
};

}  // namespace strata::q4lite
