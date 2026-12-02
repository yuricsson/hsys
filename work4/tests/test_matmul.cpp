#include "hsys/matmul_wmma.cuh"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <random>
#include <tuple>
#include <vector>

namespace {

using Reference = Eigen::Matrix<Eigen::half, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Shape = std::tuple<int, int, int>;
constexpr float tolerance = 0.01f;

Eigen::MatrixXf copy_result(const hsys::Matrix<__half>& c) {
    std::vector<__half> host(c.size());
    c.data().copy_to_host(host.data());
    Eigen::MatrixXf result(c.nrows(), c.ncols());
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            result(i, j) = __half2float(host[i * result.cols() + j]);
        }
    }
    return result;
}

void check_product(int m, int n, int k) {
    hsys::Matrix<__half> a(m, k), b(k, n);
    Reference eigen_a(m, k), eigen_b(k, n);
    std::mt19937 generator(42);
    std::uniform_int_distribution<int> sample(-4, 4);
    const auto fill = [&](hsys::Matrix<__half>& matrix, Reference& reference) {
        std::vector<__half> data(matrix.size());
        for (std::size_t i = 0; i < data.size(); ++i) {
            const float value = static_cast<float>(sample(generator)) / 16.0f;
            data[i] = __float2half_rn(value);
            reference.data()[i] = Eigen::half(value);
        }
        matrix.data().copy_from_host(data.data());
    };
    fill(a, eigen_a);
    fill(b, eigen_b);
    const Reference half_expected = eigen_a * eigen_b;
    const Eigen::MatrixXf expected = half_expected.cast<float>();
    const Eigen::MatrixXf actual = copy_result(a * b);

    ASSERT_EQ(actual.rows(), expected.rows());
    ASSERT_EQ(actual.cols(), expected.cols());
    EXPECT_TRUE(actual.isApprox(expected, tolerance));
    EXPECT_LE((actual - expected).cwiseAbs().maxCoeff(), tolerance);
}

class HalfProduct : public testing::TestWithParam<Shape> {};

TEST_P(HalfProduct, MatchesEigen) {
    const auto [m, n, k] = GetParam();
    check_product(m, n, k);
}

std::string shape_name(const testing::TestParamInfo<Shape>& info) {
    const auto [m, n, k] = info.param;
    return "M" + std::to_string(m) + "_N" + std::to_string(n) + "_K" + std::to_string(k);
}

INSTANTIATE_TEST_SUITE_P(AllSizes, HalfProduct,
    testing::Combine(testing::Values(16, 32, 64, 128, 256, 512),
                     testing::Values(16, 32, 64, 128, 256, 512),
                     testing::Values(16, 32, 64, 128, 256, 512)),
    shape_name);

TEST(HalfOperator, DirectWmma) {
    if (!hsys::wmma_available()) {
        GTEST_SKIP() << "WMMA requires a Tensor Core GPU and a compatible build";
    }
    hsys::Matrix<__half> a(32, 48), b(48, 16), c(32, 16);
    const std::vector<__half> left(a.size(), __float2half_rn(0.5f));
    const std::vector<__half> right(b.size(), __float2half_rn(-0.25f));
    a.data().copy_from_host(left.data());
    b.data().copy_from_host(right.data());
    hsys::matmul_wmma(a.view(), b.view(), c.view());
    EXPECT_TRUE(copy_result(c).isConstant(-6.0f, 0.0f));
}

TEST(HalfOperator, IncompatibleDimensions) {
    const hsys::Matrix<__half> a(16, 32), b(16, 16);
    EXPECT_THROW(static_cast<void>(a * b), std::invalid_argument);
}

TEST(HalfOperator, PartialTiles) {
    check_product(19, 17, 33);
}

TEST(HalfOperator, EmptyInnerDimension) {
    const hsys::Matrix<__half> a(16, 0), b(0, 32);
    const auto result = copy_result(a * b);
    EXPECT_EQ(result.rows(), 16);
    EXPECT_EQ(result.cols(), 32);
    EXPECT_TRUE(result.isZero(0.0f));
}

TEST(HalfOperator, EmptyOutput) {
    const hsys::Matrix<__half> a(0, 16), b(16, 32);
    const auto result = a * b;
    EXPECT_EQ(result.nrows(), 0);
    EXPECT_EQ(result.ncols(), 32);
    EXPECT_EQ(result.size(), 0);
}

}  // namespace
