#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <random>
#include <stdexcept>
#include <string>

#include "hsys/vecadd.cuh"

namespace {

constexpr float kTolerance = 1e-6F;

/// Reproducible values in [-1, 1].
Eigen::VectorXf random_vector(Eigen::Index n, unsigned int seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  return Eigen::VectorXf::NullaryExpr(n,
                                      [&] { return distribution(generator); });
}

hsys::Vector<float> upload(const Eigen::VectorXf& host) {
  hsys::Vector<float> device(static_cast<std::size_t>(host.size()));
  device.data().copy_from_host(host.data());
  return device;
}

Eigen::VectorXf download(const hsys::Vector<float>& device) {
  Eigen::VectorXf host(static_cast<Eigen::Index>(device.size()));
  device.data().copy_to_host(host.data());
  return host;
}

void expect_equal(const Eigen::VectorXf& actual,
                  const Eigen::VectorXf& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  // isApprox compares relative to the norm of the vectors...
  EXPECT_TRUE(actual.isApprox(expected, kTolerance));
  // ...so the absolute error of every element is checked as well.
  EXPECT_LE((actual - expected).cwiseAbs().maxCoeff(), kTolerance);
}

class VecAddSizes : public ::testing::TestWithParam<int> {};

TEST_P(VecAddSizes, MatchesEigen) {
  const Eigen::VectorXf a = random_vector(GetParam(), 1);
  const Eigen::VectorXf b = random_vector(GetParam(), 2);

  const hsys::Vector<float> device_a = upload(a);
  const hsys::Vector<float> device_b = upload(b);
  const hsys::Vector<float> sum = device_a + device_b;

  expect_equal(download(sum), a + b);
  // The operands must stay unchanged.
  expect_equal(download(device_a), a);
  expect_equal(download(device_b), b);
}

INSTANTIATE_TEST_SUITE_P(Sizes, VecAddSizes,
                         ::testing::Values(1, 2, 3, 127, 128, 129, 512, 1024,
                                           1029),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return "n" + std::to_string(info.param);
                         });

// Sizes around the block size of the kernel (256 threads).
INSTANTIATE_TEST_SUITE_P(BlockBoundary, VecAddSizes,
                         ::testing::Values(255, 256, 257),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return "n" + std::to_string(info.param);
                         });

TEST(VecAdd, EmptyVectors) {
  const hsys::Vector<float> a(0);
  const hsys::Vector<float> b(0);
  EXPECT_EQ((a + b).size(), 0U);
}

TEST(VecAdd, SizeMismatchThrows) {
  const hsys::Vector<float> a(3);
  const hsys::Vector<float> b(4);
  EXPECT_THROW(a + b, std::invalid_argument);

  hsys::Vector<float> wrong_result(5);
  EXPECT_THROW(hsys::add(a, a, wrong_result), std::invalid_argument);
}

TEST(VecAdd, SameOperandTwice) {
  const Eigen::VectorXf a = random_vector(1029, 3);
  const hsys::Vector<float> device_a = upload(a);
  expect_equal(download(device_a + device_a), a + a);
}

TEST(VecAdd, ResultMayAliasAnOperand) {
  const Eigen::VectorXf a = random_vector(513, 4);
  const Eigen::VectorXf b = random_vector(513, 5);
  hsys::Vector<float> device_a = upload(a);
  hsys::add(device_a, upload(b), device_a);
  expect_equal(download(device_a), a + b);
}

TEST(VecAdd, ChainedAddition) {
  const Eigen::VectorXf a = random_vector(777, 6);
  const Eigen::VectorXf b = random_vector(777, 7);
  const Eigen::VectorXf c = random_vector(777, 8);
  expect_equal(download(upload(a) + upload(b) + upload(c)), a + b + c);
}

template <typename T>
class VecAddTypes : public ::testing::Test {};

using ElementTypes = ::testing::Types<float, double, int>;
TYPED_TEST_SUITE(VecAddTypes, ElementTypes);

TYPED_TEST(VecAddTypes, MatchesEigen) {
  using Reference = Eigen::Matrix<TypeParam, Eigen::Dynamic, 1>;
  const Reference a = Reference::LinSpaced(1000, TypeParam(0), TypeParam(999));
  const Reference b = a.reverse();

  hsys::Vector<TypeParam> device_a(1000);
  hsys::Vector<TypeParam> device_b(1000);
  device_a.data().copy_from_host(a.data());
  device_b.data().copy_from_host(b.data());

  const auto sum = device_a + device_b;
  Reference actual(1000);
  sum.data().copy_to_host(actual.data());
  EXPECT_TRUE(actual.cwiseEqual(a + b).all());
}

}  // namespace
