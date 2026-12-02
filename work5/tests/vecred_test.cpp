#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <tuple>

#include "hsys/data.cuh"
#include "hsys/vecred.cuh"

namespace {

using hsys::work5::Reduction;
using Parameters = std::tuple<Reduction, int>;

class VectorSum : public testing::TestWithParam<Parameters> {};

TEST_P(VectorSum, MatchesEigen) {
    const auto [method, size] = GetParam();
    Eigen::VectorXf input(size);
    for (int i = 0; i < size; ++i) {
        input[i] = size > 1037 ? static_cast<float>((i % 23) - 10) / 64.0f
                               : std::sin(i * 0.7f) + 0.125f;
    }

    hsys::Data<float> device_input(size);
    hsys::Data<float> device_result(1);
    device_input.copy_from_host(input.data());
    HSYS_CUDA_CHECK(cudaMemset(device_result.data(), 0, sizeof(float)));
    hsys::work5::launch_vecred(method, {device_input.data(), device_input.size()},
                             device_result.data());

    float result = 0.0f;
    device_result.copy_to_host(&result);
    EXPECT_NEAR(result, input.sum(), 1e-4);
}

INSTANTIATE_TEST_SUITE_P(
    Reduction, VectorSum,
    testing::Combine(testing::Values(Reduction::NoBr, Reduction::Br),
                     testing::Values(1, 2, 3, 127, 129, 512, 541, 1037, 262149)),
    ([](const testing::TestParamInfo<Parameters>& info) {
        const auto [method, size] = info.param;
        return std::string(method == Reduction::Br ? "Br_" : "NoBr_") + std::to_string(size);
    }));

}  // namespace
