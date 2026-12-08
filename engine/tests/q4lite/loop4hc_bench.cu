#include "loop4hc_test_util.hpp"

#include <iomanip>

using namespace strata::q4lite;
using namespace loop4hc_test;

namespace {

void benchmark(const Loop4HCSidecar& sidecar, const Reference& reference, bool workspace) {
    DeviceBuffers device;
    const std::string prefix = workspace ? "workspace_entry." :
        "cross_pass_mixers." + std::to_string(sidecar.config().mixer_layers.front()) + ".";
    auto upload = [&](const char* name, size_t count) { return device.upload(sidecar.tensor(prefix + name), count); };
    const Loop4HCHorizon horizon{1, 0};
    Loop4HCBridgeWeights weights{};
    weights.depth.query = upload("q_proj", kLoop4HCWidth * kLoop4HCQuery);
    weights.depth.key = upload("k_proj", kLoop4HCWidth * kLoop4HCQuery);
    weights.depth.key_transposed = device.upload(transpose_key(sidecar.tensor(prefix + "k_proj")));
    weights.depth.horizon = device.upload(sidecar.query_horizon(prefix, horizon));
    weights.depth.anchor_bias = upload(workspace ? "anchor_logit_bias" : "self_logit_bias", kLoop4HCStreams);
    weights.depth.history_bias = upload("slot_bias", kLoop4HCMaxHistory * kLoop4HCStreams);
    weights.norm_mixed = upload(workspace ? "norm_s.weight" : "norm.weight", kLoop4HCWidth);
    const float* norm_anchor = workspace ? upload("norm_a.weight", kLoop4HCWidth) : nullptr;
    weights.down = upload(workspace ? "entry_a" : "mix_a", kLoop4HCRank * kLoop4HCWidth * (workspace ? 2 : 1));
    weights.up = upload(workspace ? "entry_b" : "mix_b", kLoop4HCWidth * kLoop4HCRank);
    weights.attention_gate = device.upload(sidecar.fold_gate(prefix + (workspace ? "g_open" : "g_state"), horizon));
    weights.correction_gate = device.upload(sidecar.fold_gate(prefix + (workspace ? "g_mix" : "gamma"), horizon));

    constexpr int max_rows = 4;
    Loop4HCBridgeRows rows{};
    rows.anchor = device.upload(repeat_rows(reference.read("anchor"), max_rows));
    rows.output = device.allocate(max_rows * kLoop4HCWidth);
    for (int slot = 0; slot < kLoop4HCMaxHistory; ++slot)
        rows.history[slot] = device.upload(repeat_rows(reference.read("previous." + std::to_string(slot)), max_rows));
    rows.history_count = kLoop4HCMaxHistory;
    auto* scratch = device.allocate(workspace ? loop4hc_workspace_scratch_floats(max_rows) : loop4hc_mixer_scratch_floats(max_rows));
    cudaEvent_t start, finish;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&finish), "create finish event");
    auto launch = [&]() {
        return workspace ? launch_loop4hc_workspace(weights, norm_anchor, rows, scratch, sidecar.config().rms_eps, nullptr)
                         : launch_loop4hc_mixer(weights, rows, scratch, sidecar.config().rms_eps, nullptr);
    };
    constexpr int warmup = 20;
    constexpr int iterations = 200;
    for (int count : {1, 2, 4}) {
        rows.count = count;
        for (int i = 0; i < warmup; ++i) check_cuda(launch(), "warmup launch");
        check_cuda(cudaEventRecord(start), "start event");
        for (int i = 0; i < iterations; ++i) check_cuda(launch(), "benchmark launch");
        check_cuda(cudaEventRecord(finish), "finish event");
        check_cuda(cudaEventSynchronize(finish), "benchmark synchronize");
        float elapsed = 0.f;
        check_cuda(cudaEventElapsedTime(&elapsed, start, finish), "elapsed time");
        std::cout << (workspace ? "workspace" : "mixer") << ' ' << count << ' ' << rows.history_count << ' '
                  << std::fixed << std::setprecision(6) << elapsed / iterations << '\n';
    }
    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(finish), "destroy finish event");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: loop4hc_bench WEIGHTS JSON SHA256 REFERENCE\n";
        return 2;
    }
    try {
        Loop4HCSidecar sidecar;
        std::string error;
        if (!sidecar.load(argv[1], argv[2], argv[3], error)) throw std::runtime_error(error);
        const Reference reference(argv[4]);
        std::cout << "bridge rows history ms_per_call\n";
        benchmark(sidecar, reference, true);
        benchmark(sidecar, reference, false);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
