#include "loop4hc_sidecar.hpp"

#include <iostream>

using namespace strata::q4lite;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: loop4hc_loader_test WEIGHTS JSON SHA256\n";
        return 2;
    }
    Loop4HCSidecar sidecar;
    std::string err;
    if (!sidecar.load(argv[1], argv[2], argv[3], err)) {
        std::cerr << err << '\n';
        return 1;
    }
    const auto& config = sidecar.config();
    if (sidecar.tensor_count() != 76 || config.core_start != 12 || config.core_end != 28 ||
        config.mixer_layers != std::vector<int>{15, 19, 23, 27} || config.rms_eps != 1e-6f ||
        !(sidecar.tensor("workspace_entry.anchor_logit_bias")[0] < 0.f)) {
        std::cerr << "loaded checkpoint does not match the v3.0 fixture\n";
        return 2;
    }
    std::cout << "accepted " << sidecar.tensor_count() << " FP32 tensors, core ["
              << config.core_start << ',' << config.core_end << ")\n";
}
