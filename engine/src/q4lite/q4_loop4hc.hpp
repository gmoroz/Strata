#pragma once

#include "loop4hc_workspace.hpp"
#include "q4_mixers.hpp"

#include <array>

namespace strata::q4lite {

class Loop4HCRuntime {
public:
    Loop4HCRuntime() = default;
    ~Loop4HCRuntime();
    Loop4HCRuntime(const Loop4HCRuntime&) = delete;
    Loop4HCRuntime& operator=(const Loop4HCRuntime&) = delete;

    /// Проверяет релизный сайдкар и при T > 1 размещает мосты и рабочую память на GPU.
    bool load(const std::filesystem::path& weights, const Q4Cfg& cfg, int passes, int max_tokens, bool uniform, std::string& err);
    int core_start() const { return config_.core_start; }
    int core_end() const { return config_.core_end; }

    /// Выполняет все проходы core; h на входе содержит выход prelude, на выходе — вход coda.
    template <class RunLayer>
    bool run_core(Mixers& mix, RunLayer&& run_layer, float* h, int rows, cudaStream_t stream, bool apply_bridges, std::string& err) const {
        if (!save(anchor_, h, rows, stream, err)) return false;
        for (int pass = 0; pass < passes_; ++pass) {
            mix.set_pass(pass);
            if (pass > 0) {
                if (apply_bridges) {
                    if (!enter(pass, h, rows, stream, err)) return false;
                } else if (!save(h, anchor_, rows, stream, err)) return false;
            }
            const bool keep_history = pass + 1 < passes_;
            int mixer = 0;
            for (int layer = core_start(); layer < core_end(); ++layer) {
                if (!run_layer(layer)) return false;
                if (mixer == kLoop4HCMixerCount || config_.mixer_layers[mixer] != layer) continue;
                if (apply_bridges && pass > 0 && !mix_exit(mixer, pass, h, rows, stream, err)) return false;
                if (keep_history && !save(taps_[mixer][pass], h, rows, stream, err)) return false;
                ++mixer;
            }
            if (keep_history && !save(exits_[pass], h, rows, stream, err)) return false;
        }
        if (!apply_bridges && !save(h, exits_[0], rows, stream, err)) return false;
        return true;
    }

private:
    using History = std::array<float*, kLoop4HCMaxHistory>;
    struct Bridge {
        std::array<Loop4HCBridgeWeights, kLoop4HCMaxHistory> weights;
        const float* norm_anchor = nullptr;
    };

    bool allocate_rows(int max_tokens, std::string& err);
    bool upload(const float* host, size_t count, const float*& device, std::string& err);
    bool upload_bridge(const Loop4HCSidecar& sidecar, const std::string& prefix, bool workspace, Bridge& bridge, std::string& err);
    bool enter(int pass, float* h, int rows, cudaStream_t stream, std::string& err) const;
    bool mix_exit(int mixer, int pass, float* h, int rows, cudaStream_t stream, std::string& err) const;
    static bool save(float* dst, const float* h, int rows, cudaStream_t stream, std::string& err);

    Loop4HCConfig config_;
    int passes_ = 1;
    Bridge entry_;
    std::array<Bridge, kLoop4HCMixerCount> mixers_;
    std::vector<float*> device_weights_;
    float* arena_ = nullptr;
    float* scratch_ = nullptr;
    float* anchor_ = nullptr;
    History exits_{};
    std::array<History, kLoop4HCMixerCount> taps_{};
};

}  // namespace strata::q4lite
