#include <gtest/gtest.h>

#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "hsys/matmul.cuh"

namespace {

using hsys::Data;
using hsys::Matrix;
using hsys::MatrixView;

static_assert(std::is_trivially_copyable_v<MatrixView<float>>);
static_assert(std::is_trivially_copyable_v<MatrixView<double>>);

std::vector<float> download(const Data<float>& data) {
  std::vector<float> host(data.size());
  data.copy_to_host(host.data());
  return host;
}

TEST(DataTest, CopyIsDeep) {
  const std::vector<float> first{1, 2, 3};
  const std::vector<float> second{4, 5, 6};
  Data<float> source(first.size());
  source.copy_from_host(first.data());

  const Data<float> copy(source);
  source.copy_from_host(second.data());

  EXPECT_NE(copy.data(), source.data());
  EXPECT_EQ(download(copy), first);
}

TEST(DataTest, CopyAndSelfAssignment) {
  const std::vector<float> values{1, 2, 3};
  Data<float> source(values.size());
  source.copy_from_host(values.data());
  Data<float> target(1);

  target = source;
  const Data<float>& alias = target;
  target = alias;

  EXPECT_EQ(download(target), values);
}

TEST(DataTest, MoveTransfersOwnership) {
  Data<float> source(4);
  const float* pointer = source.data();

  Data<float> moved(std::move(source));
  Data<float> assigned(1);
  assigned = std::move(moved);

  EXPECT_EQ(assigned.data(), pointer);
  EXPECT_EQ(assigned.size(), 4U);
  EXPECT_EQ(source.data(), nullptr);  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(moved.data(), nullptr);   // NOLINT(bugprone-use-after-move)
}

TEST(MatrixTest, CopySharesData) {
  const Matrix<float> original(2, 3);
  const Matrix<float> copy = original;

  EXPECT_EQ(&copy.data(), &original.data());
  EXPECT_NE(&copy.view(), &original.view());
  EXPECT_EQ(copy.size(), 6U);
}

TEST(MatrixTest, MoveResetsSourceView) {
  Matrix<float> source(2, 3);

  const Matrix<float> moved(std::move(source));

  EXPECT_EQ(moved.size(), 6U);
  EXPECT_EQ(source.size(), 0U);  // NOLINT(bugprone-use-after-move)
}

TEST(MatmulEdgeTest, KnownRowMajorProduct) {
  const std::vector<float> a_values{1, 2, 3, 4, 5, 6};     // 2 x 3
  const std::vector<float> b_values{7, 8, 9, 10, 11, 12};  // 3 x 2
  Matrix<float> a(2, 3);
  Matrix<float> b(3, 2);
  a.data().copy_from_host(a_values.data());
  b.data().copy_from_host(b_values.data());

  const auto c = a * b;

  EXPECT_EQ(download(c.data()), (std::vector<float>{58, 64, 139, 154}));
}

TEST(MatmulEdgeTest, DoublePrecision) {
  const double a_value = 1.5;
  const double b_value = 4.0;
  Matrix<double> a(1, 1);
  Matrix<double> b(1, 1);
  a.data().copy_from_host(&a_value);
  b.data().copy_from_host(&b_value);

  double result = 0.0;
  (a * b).data().copy_to_host(&result);

  EXPECT_DOUBLE_EQ(result, 6.0);
}

TEST(MatmulEdgeTest, ZeroInnerDimensionGivesZeroMatrix) {
  const auto c = Matrix<float>(2, 0) * Matrix<float>(0, 2);

  EXPECT_EQ(download(c.data()), std::vector<float>(4, 0.0F));
}

TEST(MatmulEdgeTest, EmptyResult) {
  const auto c = Matrix<float>(0, 3) * Matrix<float>(3, 2);

  EXPECT_EQ(c.size(), 0U);
  EXPECT_EQ(c.ncols(), 2U);
}

TEST(MatmulEdgeTest, IncompatibleSizesThrow) {
  const Matrix<float> a(2, 3);
  const Matrix<float> b(2, 3);

  EXPECT_THROW(a * b, std::invalid_argument);
}

}  // namespace
