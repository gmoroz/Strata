#include "loop4hc_sidecar.hpp"

#include "../image/vae/safetensors_lite.hpp"
#include "../inkling2/ink_json.h"
#include "strata/artifact/sha256.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace strata::q4lite {
namespace {

constexpr size_t kMaxConfigBytes = 4096;
constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxFileBytes = 80 * 1024 * 1024;
constexpr int kWorkspaceTensorCount = 16;
constexpr int kMixerTensorCount = 15;
constexpr int kTensorCount = kWorkspaceTensorCount + kLoop4HCMixerCount * kMixerTensorCount;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

using ink2::JVal;
using image::StFile;
using Shape = std::vector<int64_t>;
using Schema = std::map<std::string, Shape>;

size_t file_size(std::ifstream& file, size_t limit) {
    const auto size = file.tellg();
    if (size < 0 || static_cast<uint64_t>(size) > limit)
        throw std::runtime_error("invalid file size");
    file.seekg(0);
    return static_cast<size_t>(size);
}

void read_exact(std::ifstream& file, char* buffer, size_t bytes) {
    if (!file.read(buffer, static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("short read");
}

void require_int(const JVal& json, const char* key, int expected) {
    const auto& value = json.at(key);
    if (!value.is_int || value.inum != expected)
        throw std::runtime_error(std::string("unsupported ") + key);
}

Loop4HCConfig read_config(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open JSON " + path.string());
    std::string text(file_size(file, kMaxConfigBytes), '\0');
    read_exact(file, text.data(), text.size());
    const auto json = ink2::json_parse_exact(text);
    if (json.at("version").str() != "loop4-hc-v3.0-zero-lora" ||
        json.at("base_model_id").str() != "Qwen/Qwen4-35B-A3B")
        throw std::runtime_error("expected Loop4-HC v3.0 zero-LoRA for Qwen4-35B-A3B");

    require_int(json, "num_hidden_layers", kLoop4HCLayers);
    require_int(json, "hidden_size", kLoop4HCHidden);
    require_int(json, "hc_count", kLoop4HCStreams);
    require_int(json, "query_dim", kLoop4HCQuery);
    require_int(json, "entry_rank", kLoop4HCRank);
    require_int(json, "mixer_rank", kLoop4HCRank);
    require_int(json, "max_trained_passes", kLoop4HCMaxPasses);
    require_int(json, "lora_rank", 0);
    require_int(json, "coda_lora_rank", 0);
    require_int(json, "router_lora_rank", 0);
    if (!json.at("per_pass_conditioning").bv())
        throw std::runtime_error("expected per_pass_conditioning");

    constexpr int core_start = 12;
    constexpr int core_end = 28;
    constexpr double rms_eps = 1e-6;
    require_int(json, "core_start", core_start);
    require_int(json, "core_end", core_end);
    if (json.at("rms_eps").f() != rms_eps) throw std::runtime_error("unsupported rms_eps");
    const auto& layers = json.at("mixer_layers");
    if (layers.t != JVal::ARR || layers.a.size() != kLoop4HCMixerCount)
        throw std::runtime_error("expected four mixer_layers");
    Loop4HCConfig config{core_start, core_end, static_cast<float>(rms_eps), {}};
    int last = core_start - 1;
    for (const auto& layer : layers.a) {
        if (!layer.is_int || layer.inum <= last || layer.inum >= core_end)
            throw std::runtime_error("expected increasing mixer_layers inside the core");
        last = static_cast<int>(layer.inum);
        config.mixer_layers.push_back(last);
    }
    return config;
}

void add_bridge(Schema& schema, const std::string& prefix, bool workspace) {
    constexpr int hc = kLoop4HCStreams, hidden = kLoop4HCHidden, width = kLoop4HCWidth;
    constexpr int slots = kLoop4HCMaxHistory, query = kLoop4HCQuery, rank = kLoop4HCRank;
    auto add = [&](const std::string& name, Shape shape) {
        schema.emplace(prefix + name, std::move(shape));
    };
    for (auto name : {"q_proj", "k_proj"}) add(name, {hc, hidden, query});
    for (auto name : {"q_pass_emb", "q_rem_emb"}) add(name, {slots, hc, query});
    add(workspace ? "anchor_logit_bias" : "self_logit_bias", {hc});
    add("slot_bias", {slots, hc});
    add(workspace ? "entry_a" : "mix_a", {rank, workspace ? 2 * width : width});
    add(workspace ? "entry_b" : "mix_b", {width, rank});
    add(workspace ? "norm_s.weight" : "norm.weight", {hc, hidden});
    if (workspace) add("norm_a.weight", {hc, hidden});

    const char* gate = workspace ? "g_open" : "g_state";
    const char* correction = workspace ? "g_mix" : "gamma";
    for (std::string stem : {gate, correction}) {
        add(stem + "_base", {hc, hidden});
        add(stem + "_pass", {slots, hc, hidden});
        add(stem + "_rem", {slots, hc, hidden});
    }
}

std::string sha256(const uint8_t* prefix, size_t prefix_size, const std::string& header,
                   const std::vector<float>& weights) {
    artifact::Sha256 hash;
    hash.update(prefix, prefix_size);
    hash.update(reinterpret_cast<const uint8_t*>(header.data()), header.size());
    hash.update(reinterpret_cast<const uint8_t*>(weights.data()), weights.size() * sizeof(float));
    const auto digest = hash.finish();
    constexpr char hex[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(2 * digest.size());
    for (auto byte : digest) {
        encoded.push_back(hex[byte >> 4]);
        encoded.push_back(hex[byte & 15]);
    }
    return encoded;
}

StFile read_checkpoint(const std::filesystem::path& path, std::string_view expected,
                       std::vector<float>& weights) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open weights " + path.string());
    const size_t size = file_size(file, kMaxFileBytes);
    uint8_t prefix[8];
    if (size < sizeof(prefix)) throw std::runtime_error("short safetensors prefix");
    read_exact(file, reinterpret_cast<char*>(prefix), sizeof(prefix));
    uint64_t header_size = 0;
    for (size_t i = sizeof(prefix); i > 0; --i) header_size = (header_size << 8) | prefix[i - 1];
    if (header_size == 0 || header_size > kMaxHeaderBytes || header_size > size - sizeof(prefix))
        throw std::runtime_error("invalid safetensors header size");
    std::string header(static_cast<size_t>(header_size), '\0');
    read_exact(file, header.data(), header.size());
    const size_t bytes = size - sizeof(prefix) - header.size();
    if (bytes == 0 || bytes % sizeof(float) != 0)
        throw std::runtime_error("invalid FP32 payload size");
    weights.resize(bytes / sizeof(float));
    read_exact(file, reinterpret_cast<char*>(weights.data()), bytes);
    if (file.peek() != std::char_traits<char>::eof() || file.bad())
        throw std::runtime_error("weights changed while reading");

    const auto actual = sha256(prefix, sizeof(prefix), header, weights);
    if (actual != expected)
        throw std::runtime_error("SHA-256 mismatch (expected " + std::string(expected) + ", got " + actual + ")");
    StFile tensors;
    const auto err = image::st_parse_header(header, tensors);
    if (!err.empty()) throw std::runtime_error(err);
    return tensors;
}

std::map<std::string, size_t> validate_tensors(const StFile& file, const Loop4HCConfig& config, size_t bytes) {
    Schema schema;
    add_bridge(schema, "workspace_entry.", true);
    for (int layer : config.mixer_layers)
        add_bridge(schema, "cross_pass_mixers." + std::to_string(layer) + ".", false);
    for (const auto& [name, shape] : schema) {
        const auto tensor = file.tensors.find(name);
        if (tensor == file.tensors.end()) throw std::runtime_error("missing tensor " + name);
        const auto& meta = tensor->second;
        if (meta.dtype != "F32") throw std::runtime_error("expected F32 for " + name);
        if (meta.shape != shape) throw std::runtime_error("wrong shape for " + name);
        size_t tensor_bytes = sizeof(float);
        for (auto dim : shape) tensor_bytes *= static_cast<size_t>(dim);
        if (meta.begin % sizeof(float) != 0 || meta.end > bytes || meta.end - meta.begin != tensor_bytes)
            throw std::runtime_error("invalid data_offsets for " + name);
    }
    if (file.tensors.size() != kTensorCount) {
        for (const auto& entry : file.tensors)
            if (!schema.count(entry.first)) throw std::runtime_error("unexpected tensor " + entry.first);
        throw std::runtime_error("wrong tensor count");
    }
    std::map<std::string, size_t> offsets;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& [name, meta] : file.tensors) {
        offsets.emplace(name, static_cast<size_t>(meta.begin / sizeof(float)));
        ranges.emplace_back(meta.begin, meta.end);
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t cursor = 0;
    for (const auto& [begin, end] : ranges) {
        if (begin != cursor) throw std::runtime_error("overlapping or gapped FP32 payload");
        cursor = end;
    }
    if (cursor != bytes) throw std::runtime_error("unclaimed FP32 payload");
    return offsets;
}

}  // namespace

bool Loop4HCSidecar::load(const std::filesystem::path& weights, const std::filesystem::path& json,
                         std::string_view expected_sha256, std::string& err) {
    try {
        auto config = read_config(json);
        std::vector<float> payload;
        const auto header = read_checkpoint(weights, expected_sha256, payload);
        auto offsets = validate_tensors(header, config, payload.size() * sizeof(float));
        config_ = std::move(config);
        offsets_ = std::move(offsets);
        weights_ = std::move(payload);
        err.clear();
        return true;
    } catch (const std::runtime_error& ex) {
        err = "Loop4-HC: " + std::string(ex.what());
        return false;
    }
}

namespace {

const float* horizon_row(const float* table, int index, int width) {
    const int slot = std::clamp(index, 0, kLoop4HCMaxHistory - 1);
    return table + slot * width;
}

}  // namespace

std::vector<float> Loop4HCSidecar::query_horizon(const std::string& prefix, Loop4HCHorizon horizon) const {
    constexpr int width = kLoop4HCStreams * kLoop4HCQuery;
    const auto* pass = horizon_row(tensor(prefix + "q_pass_emb"), horizon.pass_index, width);
    const auto* remaining = horizon_row(tensor(prefix + "q_rem_emb"), horizon.remaining, width);
    std::vector<float> embedding(width);
    for (int i = 0; i < width; ++i) embedding[i] = pass[i] + remaining[i];
    return embedding;
}

std::vector<float> Loop4HCSidecar::fold_gate(const std::string& stem, Loop4HCHorizon horizon) const {
    const auto* base = tensor(stem + "_base");
    const auto* pass = horizon_row(tensor(stem + "_pass"), horizon.pass_index, kLoop4HCWidth);
    const auto* remaining = horizon_row(tensor(stem + "_rem"), horizon.remaining, kLoop4HCWidth);
    std::vector<float> gate(kLoop4HCWidth);
    for (int i = 0; i < kLoop4HCWidth; ++i) gate[i] = std::tanh(base[i] + pass[i] + remaining[i]);
    return gate;
}

}  // namespace strata::q4lite
