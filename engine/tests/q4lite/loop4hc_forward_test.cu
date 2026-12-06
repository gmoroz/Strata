#include "loop4hc_test_util.hpp"
#include "q4_loop4hc.hpp"

using namespace strata::q4lite;
using namespace loop4hc_test;

namespace {

constexpr int kPasses = 3;
constexpr int kThreads = 256;

class PassRecorder final : public Mixers {
public:
    bool init(const GpuModel&, const EngineOptions&, std::string&) override { return false; }
    void destroy() override {}
    void reset() override {}
    bool gdn(int, const float*, const float*, int, int, float*, cudaStream_t, std::string&) override { return false; }
    bool attn(int, const float*, const float*, int, int, float*, cudaStream_t, std::string&) override { return false; }
    void set_pass(int pass) override { active = pass; }

    int active = -1;
};

// the pass term stands in for each pass's own caches: without it m0 and the last exit coincide
__global__ void affine_layer(float* hidden, int layer, int pass) {
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < kValues) hidden[index] = hidden[index] * 0.96875f + ((layer + 1) / 1024.f + pass / 4096.f);
}

bool test_core_three_passes_match_pytorch(const char* weights, const Reference& reference, bool apply_bridges) {
    Q4Cfg cfg{};
    cfg.D = kLoop4HCHidden;
    cfg.hc = kLoop4HCStreams;
    cfg.n_layers = kLoop4HCLayers;
    Loop4HCRuntime adapter;
    std::string err;
    if (!adapter.load(weights, cfg, kPasses, kRows, apply_bridges, err)) throw std::runtime_error(err);

    DeviceBuffers device;
    auto* hidden = device.upload(reference.read("anchor"));
    std::array<float*, kPasses - 1> entries{};
    for (auto& entry : entries) entry = device.allocate(kValues);
    PassRecorder recorder;
    std::vector<std::pair<int, int>> visits;
    auto layer_step = [&](int layer) {
        visits.emplace_back(recorder.active, layer);
        if (layer == adapter.core_start() && recorder.active > 0) {
            auto* entry = entries.at(recorder.active - 1);
            check_cuda(cudaMemcpyAsync(entry, hidden, kValues * sizeof(float), cudaMemcpyDeviceToDevice), "record workspace entry");
        }
        affine_layer<<<(kValues + kThreads - 1) / kThreads, kThreads>>>(hidden, layer, recorder.active);
        check_cuda(cudaGetLastError(), "affine layer launch");
        return true;
    };
    if (!adapter.run_core(recorder, layer_step, hidden, kRows, nullptr, apply_bridges, err)) throw std::runtime_error(err);

    std::vector<std::pair<int, int>> expected_visits;
    for (int pass = 0; pass < kPasses; ++pass)
        for (int layer = adapter.core_start(); layer < adapter.core_end(); ++layer)
            expected_visits.emplace_back(pass, layer);
    bool matches = visits == expected_visits;
    if (!matches) std::cerr << "wrong pass or layer sequence\n";
    for (int pass = 1; pass < kPasses; ++pass) {
        const auto key = std::string(apply_bridges ? "uniform.entry." : "split.entry.") + std::to_string(pass);
        matches &= compare(key, entries[pass - 1], reference.read(key));
    }
    const auto exit_key = apply_bridges ? "uniform.exit" : "split.exit";
    matches &= compare(exit_key, hidden, reference.read(exit_key));
    return matches;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: loop4hc_forward_test RELEASE_WEIGHTS REFERENCE\n";
        return 2;
    }
    try {
        const Reference reference(argv[2]);
        const bool uniform = test_core_three_passes_match_pytorch(argv[1], reference, true);
        const bool prefill = test_core_three_passes_match_pytorch(argv[1], reference, false);
        const bool decode = test_core_three_passes_match_pytorch(argv[1], reference, true);
        return uniform && prefill && decode ? 0 : 1;
    } catch (const std::runtime_error& ex) {
        std::cerr << ex.what() << '\n';
        return 2;
    }
}
