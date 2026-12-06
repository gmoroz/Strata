#include "q4_loop4hc_mode.hpp"

#include <cstdio>

using namespace strata::q4lite;

namespace {

int failures = 0;

// Explicit check instead of assert: the test stays meaningful in a Release (-DNDEBUG) build.
void expect(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "loop4hc_mode_test: FAILED %s\n", what);
    ++failures;
}

}  // namespace

int main() {
    Loop4HCMode mode = Loop4HCMode::prompt_split;
    expect(parse_loop4hc_mode("uniform", mode), "uniform parses");
    expect(mode == Loop4HCMode::uniform, "uniform selected");
    expect(parse_loop4hc_mode("prompt-split", mode), "prompt-split parses");
    expect(mode == Loop4HCMode::prompt_split, "prompt-split selected");
    expect(!parse_loop4hc_mode("other", mode), "unknown mode rejected");
    expect(!parse_loop4hc_mode("", mode), "empty mode rejected");
    expect(!loop4hc_mode_has_sidecar(true, ""), "explicit mode without sidecar rejected");
    expect(loop4hc_mode_has_sidecar(true, "adapter.safetensors"), "explicit mode with sidecar accepted");
    expect(loop4hc_mode_has_sidecar(false, ""), "default mode without sidecar accepted");
    return failures == 0 ? 0 : 1;
}
