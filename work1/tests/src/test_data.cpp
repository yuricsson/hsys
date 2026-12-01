#include <gtest/gtest.h>

#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "hsys/data.cuh"

namespace {

using hsys::Data;

static_assert(std::is_nothrow_move_constructible_v<Data<float>>);
static_assert(std::is_nothrow_move_assignable_v<Data<float>>);

std::vector<float> iota(std::size_t n, float first) {
  std::vector<float> host(n);
  std::iota(host.begin(), host.end(), first);
  return host;
}

Data<float> make_data(const std::vector<float>& host) {
  Data<float> data(host.size());
  data.copy_from_host(host.data());
  return data;
}

std::vector<float> to_host(const Data<float>& data) {
  std::vector<float> host(data.size());
  data.copy_to_host(host.data());
  return host;
}

TEST(Data, HostRoundTrip) {
  const auto host = iota(1029, 0.0F);
  EXPECT_EQ(to_host(make_data(host)), host);
}

TEST(Data, EmptyArrayOwnsNothing) {
  Data<float> data(0);
  EXPECT_EQ(data.size(), 0U);
  EXPECT_EQ(data.data(), nullptr);
  EXPECT_NO_THROW(data.copy_to_host(nullptr));
  EXPECT_NO_THROW(data.copy_from_host(nullptr));
}

TEST(Data, CopyConstructorMakesDeepCopy) {
  const auto host = iota(128, 1.0F);
  auto source = make_data(host);
  const Data<float> copy(source);

  EXPECT_NE(copy.data(), source.data());
  source.copy_from_host(iota(128, 500.0F).data());
  EXPECT_EQ(to_host(copy), host);
}

TEST(Data, CopyAssignmentReplacesContentAndSize) {
  const auto host = iota(129, 2.0F);
  const auto source = make_data(host);
  Data<float> target(3);
  target = source;

  EXPECT_NE(target.data(), source.data());
  EXPECT_EQ(to_host(target), host);
}

TEST(Data, SelfCopyAssignmentKeepsContent) {
  const auto host = iota(64, 3.0F);
  auto data = make_data(host);
  const auto& alias = data;
  data = alias;
  EXPECT_EQ(to_host(data), host);
}

TEST(Data, MoveConstructorTransfersOwnership) {
  auto source = make_data(iota(127, 4.0F));
  const float* pointer = source.data();
  const Data<float> target(std::move(source));

  EXPECT_EQ(target.data(), pointer);
  EXPECT_EQ(source.data(), nullptr);  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(source.size(), 0U);
}

TEST(Data, MoveAssignmentTransfersOwnership) {
  auto source = make_data(iota(512, 5.0F));
  const float* pointer = source.data();
  Data<float> target(2);
  target = std::move(source);

  EXPECT_EQ(target.data(), pointer);
  EXPECT_EQ(target.size(), 512U);
  EXPECT_EQ(source.data(), nullptr);  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(source.size(), 0U);
}

TEST(Data, SelfMoveAssignmentKeepsContent) {
  const auto host = iota(32, 6.0F);
  auto data = make_data(host);
  auto& alias = data;
  data = std::move(alias);
  EXPECT_EQ(to_host(data), host);
}

TEST(Data, TooLargeAllocationThrows) {
  constexpr std::size_t kElements = std::size_t{1} << 44;  // 64 TiB
  EXPECT_THROW(Data<float>{kElements}, std::runtime_error);
  // Reset the sticky error so that it does not leak into other tests.
  static_cast<void>(cudaGetLastError());
}

}  // namespace
