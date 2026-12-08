#pragma once

#include "loop4hc_workspace.hpp"
#include "../../src/image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace loop4hc_test {

inline constexpr int kRows = 2;
inline constexpr size_t kValues = kRows * strata::q4lite::kLoop4HCWidth;
inline constexpr float kAbsTolerance = 2e-5f;
inline constexpr float kRelTolerance = 2e-5f;
inline constexpr float kRelDenominatorFloor = 1e-6f;

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceBuffers {
public:
    float* allocate(size_t count) {
        void* device = nullptr;
        check_cuda(cudaMalloc(&device, count * sizeof(float)), "cudaMalloc");
        std::unique_ptr<float, decltype(&cudaFree)> owner(static_cast<float*>(device), cudaFree);
        buffers_.push_back(std::move(owner));
        return static_cast<float*>(device);
    }

    float* upload(const float* host, size_t count) {
        auto* device = allocate(count);
        check_cuda(cudaMemcpy(device, host, count * sizeof(float), cudaMemcpyHostToDevice), "upload");
        return device;
    }

    float* upload(const std::vector<float>& host) { return upload(host.data(), host.size()); }

private:
    std::vector<std::unique_ptr<float, decltype(&cudaFree)>> buffers_;
};

inline std::vector<float> transpose_key(const float* key) {
    using namespace strata::q4lite;
    std::vector<float> transposed(kLoop4HCWidth * kLoop4HCQuery);
    for (int stream = 0; stream < kLoop4HCStreams; ++stream)
        for (int query = 0; query < kLoop4HCQuery; ++query)
            for (int hidden = 0; hidden < kLoop4HCHidden; ++hidden)
                transposed[(static_cast<size_t>(stream) * kLoop4HCQuery + query) * kLoop4HCHidden + hidden] =
                    key[(static_cast<size_t>(stream) * kLoop4HCHidden + hidden) * kLoop4HCQuery + query];
    return transposed;
}

inline std::vector<float> repeat_rows(const std::vector<float>& values, int rows) {
    using namespace strata::q4lite;
    std::vector<float> batch(static_cast<size_t>(rows) * kLoop4HCWidth);
    for (int row = 0; row < rows; ++row) {
        const auto* source = values.data() + static_cast<size_t>(row % kRows) * kLoop4HCWidth;
        std::copy(source, source + kLoop4HCWidth, batch.begin() + static_cast<size_t>(row) * kLoop4HCWidth);
    }
    return batch;
}

class Reference {
public:
    explicit Reference(const std::string& path) : path_(path) {
        const auto err = strata::image::st_read_header(path_, header_);
        if (!err.empty()) throw std::runtime_error(err);
    }

    std::vector<float> read(const std::string& name) const {
        using strata::q4lite::kLoop4HCWidth;
        const auto& tensor = header_.tensors.at(name);
        if (tensor.dtype != "F32" || tensor.shape != std::vector<int64_t>{kRows, kLoop4HCWidth} ||
            tensor.end - tensor.begin != kValues * sizeof(float))
            throw std::runtime_error("unexpected reference shape or dtype: " + name);
        std::vector<unsigned char> bytes;
        const auto err = strata::image::st_read_tensor(path_, header_, tensor, bytes);
        if (!err.empty()) throw std::runtime_error(err);
        std::vector<float> values(kValues);
        std::memcpy(values.data(), bytes.data(), bytes.size());
        return values;
    }

private:
    std::string path_;
    strata::image::StFile header_;
};

inline bool compare(const std::string& name, const float* device, const std::vector<float>& expected) {
    std::vector<float> observed(expected.size());
    const size_t bytes = expected.size() * sizeof(float);
    check_cuda(cudaMemcpy(observed.data(), device, bytes, cudaMemcpyDeviceToHost), "download");
    float max_abs = 0.f, max_rel = 0.f;
    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(expected[i]) || !std::isfinite(observed[i])) {
            ++mismatches;
            continue;
        }
        const float magnitude = std::abs(expected[i]);
        const float error = std::abs(observed[i] - expected[i]);
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(magnitude, kRelDenominatorFloor));
        if (error > kAbsTolerance + kRelTolerance * magnitude) ++mismatches;
    }
    std::cout << name << ": max_abs=" << max_abs << " max_rel=" << max_rel
              << " (atol=" << kAbsTolerance << ", rtol=" << kRelTolerance
              << ", relative denominator floor=" << kRelDenominatorFloor << "), mismatches="
              << mismatches << '/' << expected.size() << '\n';
    return mismatches == 0;
}

}  // namespace loop4hc_test
