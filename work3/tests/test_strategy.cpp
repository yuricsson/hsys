#include <gtest/gtest.h>

#include "hsys/matmul_strategy.cuh"
#include "hsys/test/eigen_convert.hpp"

TEST(Work3StrategyTest, BothLaunchersAgreeOnPartialTiles) {
    const Eigen::MatrixXf a = Eigen::MatrixXf::Random(17, 33);
    const Eigen::MatrixXf b = Eigen::MatrixXf::Random(33, 19);
    const auto device_a = hsys::test::to_device(a);
    const auto device_b = hsys::test::to_device(b);

    const auto naive = hsys::multiply(device_a, device_b, hsys::matmul_naive<float>);
    const auto tiled = device_a * device_b;
    const Eigen::MatrixXf reference = hsys::test::to_host(naive);
    const Eigen::MatrixXf result = hsys::test::to_host(tiled);
    EXPECT_TRUE(result.isApprox(reference, 1e-5F));
    EXPECT_LE((result - reference).cwiseAbs().maxCoeff(), 1e-5F);
}
