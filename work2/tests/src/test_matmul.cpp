#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cstdlib>
#include <string>
#include <tuple>

#include "hsys/matmul.cuh"
#include "hsys/test/eigen_convert.hpp"

namespace {

constexpr float kPrecision = 1e-5F;

using Sizes = std::tuple<int, int, int>;  // m, k, n

class MatmulTest : public ::testing::TestWithParam<Sizes> {};

TEST_P(MatmulTest, MatchesEigen) {
    const auto [m, k, n] = GetParam();
    std::srand(42);  // Воспроизводимые входные данные.
    // Bound the input scale for the absolute tolerance across all dot-product lengths.
    constexpr float input_scale = 0.25F;
    const Eigen::MatrixXf a = input_scale * Eigen::MatrixXf::Random(m, k);
    const Eigen::MatrixXf b = input_scale * Eigen::MatrixXf::Random(k, n);
    const Eigen::MatrixXf expected = a * b;

    const auto result = hsys::test::to_device(a) * hsys::test::to_device(b);

    ASSERT_EQ(result.nrows(), static_cast<std::size_t>(m));
    ASSERT_EQ(result.ncols(), static_cast<std::size_t>(n));
    const Eigen::MatrixXf actual = hsys::test::to_host(result);
    EXPECT_TRUE(actual.isApprox(expected, kPrecision))
        << "relative error: " << (actual - expected).norm() / expected.norm();
    const float max_error = (actual - expected).cwiseAbs().maxCoeff();
    EXPECT_LE(max_error, kPrecision) << "maximum absolute error";
}

std::string size_name(const ::testing::TestParamInfo<Sizes>& info) {
    const auto [m, k, n] = info.param;
    return "m" + std::to_string(m) + "_k" + std::to_string(k) + "_n" + std::to_string(n);
}

const auto kDims = ::testing::Values(1, 2, 3, 127, 128, 129, 512);

INSTANTIATE_TEST_SUITE_P(AllSizes, MatmulTest, ::testing::Combine(kDims, kDims, kDims),
                         size_name);

}  // namespace
