#pragma once

#include <string_view>

namespace strata::q4lite {

enum class Loop4HCMode { prompt_split, uniform };

inline bool parse_loop4hc_mode(std::string_view value, Loop4HCMode& mode) {
    if (value == "prompt-split") mode = Loop4HCMode::prompt_split;
    else if (value == "uniform") mode = Loop4HCMode::uniform;
    else return false;
    return true;
}

inline bool loop4hc_mode_has_sidecar(bool specified, std::string_view sidecar) {
    return !specified || !sidecar.empty();
}

}  // namespace strata::q4lite
