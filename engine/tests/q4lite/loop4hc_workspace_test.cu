#include "loop4hc_test_util.hpp"

using namespace strata::q4lite;
using namespace loop4hc_test;

namespace {

const std::string kPrefix = "workspace_entry.";

struct WorkspaceCase {
    Loop4HCHorizon horizon;
    int history_count;
    const char* reference;
    bool in_place = false;
};

constexpr WorkspaceCase kCases[] = {
    {{1, 0}, 0, "entry.0"},
    {{1, 0}, 1, "entry.1"},
    {{1, 0}, 2, "entry.2"},
    {{0, 1}, 1, "entry.0.1.1"},
    {{2, 0}, 3, "entry.2.0.3", true},
};

Loop4HCBridgeWeights upload_weights(const Loop4HCSidecar& sidecar, DeviceBuffers& device) {
    auto upload = [&](const char* suffix, size_t count) {
        return device.upload(sidecar.tensor(kPrefix + suffix), count);
    };
    constexpr int projection = kLoop4HCWidth * kLoop4HCQuery;
    Loop4HCBridgeWeights weights{};
    weights.depth.query = upload("q_proj", projection);
    weights.depth.key = upload("k_proj", projection);
    weights.depth.key_transposed = device.upload(transpose_key(sidecar.tensor(kPrefix + "k_proj")));
    weights.depth.anchor_bias = upload("anchor_logit_bias", kLoop4HCStreams);
    weights.depth.history_bias = upload("slot_bias", kLoop4HCMaxHistory * kLoop4HCStreams);
    weights.norm_mixed = upload("norm_s.weight", kLoop4HCWidth);
    weights.down = upload("entry_a", kLoop4HCRank * 2 * kLoop4HCWidth);
    weights.up = upload("entry_b", kLoop4HCWidth * kLoop4HCRank);
    return weights;
}

bool test_workspace_real_weights_match_pytorch(const Loop4HCSidecar& sidecar, const Reference& reference) {
    DeviceBuffers device;
    const auto fixed = upload_weights(sidecar, device);
    const auto* norm_anchor = device.upload(sidecar.tensor(kPrefix + "norm_a.weight"), kLoop4HCWidth);
    constexpr int max_rows = 5;
    auto* scratch = device.allocate(loop4hc_workspace_scratch_floats(max_rows));
    const auto anchor = reference.read("anchor");
    Loop4HCBridgeRows rows{};
    const auto* anchor_device = device.upload(repeat_rows(anchor, max_rows));
    auto* output_device = device.allocate(static_cast<size_t>(max_rows) * kLoop4HCWidth);
    for (int i = 0; i < kLoop4HCMaxHistory; ++i)
        rows.history[i] = device.upload(repeat_rows(reference.read("previous." + std::to_string(i)), max_rows));

    bool matches = true;
    for (const auto& test : kCases) {
        DeviceBuffers conditioned;
        auto* aliased = test.in_place ? conditioned.upload(repeat_rows(anchor, max_rows)) : nullptr;
        rows.anchor = test.in_place ? aliased : anchor_device;
        rows.output = test.in_place ? aliased : output_device;
        auto weights = fixed;
        weights.depth.horizon = conditioned.upload(sidecar.query_horizon(kPrefix, test.horizon));
        weights.attention_gate = conditioned.upload(sidecar.fold_gate(kPrefix + "g_open", test.horizon));
        weights.correction_gate = conditioned.upload(sidecar.fold_gate(kPrefix + "g_mix", test.horizon));
        rows.history_count = test.history_count;
        for (int count = 1; count <= max_rows; ++count) {
            rows.count = count;
            if (test.in_place) check_cuda(cudaMemcpy(aliased, anchor_device, static_cast<size_t>(count) * kLoop4HCWidth * sizeof(float), cudaMemcpyDeviceToDevice), "reset alias");
            check_cuda(launch_loop4hc_workspace(weights, norm_anchor, rows, scratch, sidecar.config().rms_eps, nullptr), "workspace launch");
            matches &= compare(std::string(test.reference) + ".rows" + std::to_string(count), rows.output,
                               repeat_rows(reference.read(test.reference), count));
        }
    }
    return matches;
}

bool test_workspace_invalid_history_rejects() {
    Loop4HCBridgeRows rows{};
    rows.count = 1;
    rows.history_count = kLoop4HCMaxHistory + 1;
    const auto status = launch_loop4hc_workspace({}, nullptr, rows, nullptr, 1e-6f, nullptr);
    return status == cudaErrorInvalidValue;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: loop4hc_workspace_test WEIGHTS JSON SHA256 REFERENCE\n";
        return 2;
    }
    try {
        Loop4HCSidecar sidecar;
        std::string err;
        if (!sidecar.load(argv[1], argv[2], argv[3], err)) throw std::runtime_error(err);
        const Reference reference(argv[4]);
        const bool matches = test_workspace_real_weights_match_pytorch(sidecar, reference);
        const bool rejects = test_workspace_invalid_history_rejects();
        if (!rejects) std::cerr << "workspace did not reject too many history slots\n";
        return matches && rejects ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 2;
    }
}
