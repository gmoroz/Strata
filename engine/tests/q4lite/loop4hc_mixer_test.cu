#include "loop4hc_test_util.hpp"

using namespace strata::q4lite;
using namespace loop4hc_test;

namespace {

bool test_mixer_real_weights_match_pytorch(const Loop4HCSidecar& sidecar, const Reference& reference) {
    DeviceBuffers device;
    constexpr int max_rows = 5;
    Loop4HCBridgeRows rows{};
    rows.anchor = device.upload(repeat_rows(reference.read("anchor"), max_rows));
    rows.output = device.allocate(static_cast<size_t>(max_rows) * kLoop4HCWidth);
    for (int i = 0; i < kLoop4HCMaxHistory; ++i)
        rows.history[i] = device.upload(repeat_rows(reference.read("previous." + std::to_string(i)), max_rows));
    auto* scratch = device.allocate(loop4hc_mixer_scratch_floats(max_rows));
    const Loop4HCHorizon horizon{1, 0};
    bool matches = true;
    for (const int layer : sidecar.config().mixer_layers) {
        DeviceBuffers weights_device;
        const std::string prefix = "cross_pass_mixers." + std::to_string(layer) + ".";
        auto upload = [&](const char* suffix, size_t count) {
            return weights_device.upload(sidecar.tensor(prefix + suffix), count);
        };
        Loop4HCBridgeWeights weights{};
        weights.depth.query = upload("q_proj", kLoop4HCWidth * kLoop4HCQuery);
        weights.depth.key = upload("k_proj", kLoop4HCWidth * kLoop4HCQuery);
        weights.depth.key_transposed = weights_device.upload(transpose_key(sidecar.tensor(prefix + "k_proj")));
        weights.depth.horizon = weights_device.upload(sidecar.query_horizon(prefix, horizon));
        weights.depth.anchor_bias = upload("self_logit_bias", kLoop4HCStreams);
        weights.depth.history_bias = upload("slot_bias", kLoop4HCMaxHistory * kLoop4HCStreams);
        weights.norm_mixed = upload("norm.weight", kLoop4HCWidth);
        weights.down = upload("mix_a", kLoop4HCRank * kLoop4HCWidth);
        weights.up = upload("mix_b", kLoop4HCWidth * kLoop4HCRank);
        weights.attention_gate = weights_device.upload(sidecar.fold_gate(prefix + "g_state", horizon));
        weights.correction_gate = weights_device.upload(sidecar.fold_gate(prefix + "gamma", horizon));
        for (int count = 1; count <= kLoop4HCMaxHistory; ++count) {
            rows.history_count = count;
            const std::string name = "mixer." + std::to_string(layer) + "." + std::to_string(count);
            for (int batch = 1; batch <= max_rows; ++batch) {
                rows.count = batch;
                check_cuda(launch_loop4hc_mixer(weights, rows, scratch, sidecar.config().rms_eps, nullptr), "mixer launch");
                matches &= compare(name + ".rows" + std::to_string(batch), rows.output, repeat_rows(reference.read(name), batch));
            }
        }
    }
    return matches;
}

bool test_mixer_invalid_history_rejects() {
    Loop4HCBridgeRows rows{};
    rows.count = 1;
    rows.history_count = kLoop4HCMaxHistory + 1;
    return launch_loop4hc_mixer({}, rows, nullptr, 1e-6f, nullptr) == cudaErrorInvalidValue;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: loop4hc_mixer_test WEIGHTS JSON SHA256 REFERENCE\n";
        return 2;
    }
    try {
        Loop4HCSidecar sidecar;
        std::string err;
        if (!sidecar.load(argv[1], argv[2], argv[3], err)) throw std::runtime_error(err);
        const Reference reference(argv[4]);
        const bool matches = test_mixer_real_weights_match_pytorch(sidecar, reference);
        const bool rejects = test_mixer_invalid_history_rejects();
        if (!rejects) std::cerr << "mixer did not reject too many history slots\n";
        return matches && rejects ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 2;
    }
}
