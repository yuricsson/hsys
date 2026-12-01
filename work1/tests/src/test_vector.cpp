#include <gtest/gtest.h>

#include <type_traits>
#include <utility>

#include "hsys/vector.cuh"

namespace {

using hsys::Vector;
using hsys::VectorView;

static_assert(std::is_trivially_copyable_v<VectorView<float>>);
static_assert(std::is_trivially_copyable_v<VectorView<double>>);
static_assert(std::is_trivially_copyable_v<VectorView<int>>);

TEST(Vector, ViewDescribesOwnedData) {
  Vector<float> vector(129);
  EXPECT_EQ(vector.size(), 129U);
  EXPECT_EQ(vector.view().size(), 129U);
  EXPECT_EQ(&vector.view()[0], vector.data().data());
  EXPECT_EQ(&vector.view()(128), vector.data().data() + 128);
}

TEST(Vector, CopySharesDataButHasItsOwnView) {
  Vector<float> original(16);
  Vector<float> copy(original);

  EXPECT_EQ(&copy.data(), &original.data());
  EXPECT_NE(&copy.view(), &original.view());
  EXPECT_EQ(copy.size(), original.size());
}

TEST(Vector, DataOutlivesTheOriginalVector) {
  Vector<int> survivor(1);
  {
    Vector<int> temporary(3);
    const int host[] = {1, 2, 3};
    temporary.data().copy_from_host(host);
    survivor = temporary;
  }
  int result[3] = {};
  survivor.data().copy_to_host(result);
  EXPECT_EQ(result[2], 3);
}

TEST(Vector, MoveEmptiesTheSource) {
  Vector<float> source(8);
  const Vector<float> target(std::move(source));

  EXPECT_EQ(target.size(), 8U);
  EXPECT_EQ(source.size(), 0U);  // NOLINT(bugprone-use-after-move)
}

TEST(Vector, MoveAssignmentEmptiesTheSource) {
  Vector<float> source(8);
  Vector<float> target(2);
  target = std::move(source);

  EXPECT_EQ(target.size(), 8U);
  EXPECT_EQ(source.size(), 0U);  // NOLINT(bugprone-use-after-move)
}

}  // namespace
