#include <gtest/gtest.h>

#include "hsys/cuda_check.cuh"

namespace {

/// Destroys the CUDA context after the last test, so that
/// `compute-sanitizer --leak-check full` can report unreleased memory.
class DeviceReset : public ::testing::Environment {
 public:
  void TearDown() override { HSYS_CUDA_CHECK(cudaDeviceReset()); }
};

// GoogleTest takes ownership of the environment.
const auto* const kDeviceReset =
    ::testing::AddGlobalTestEnvironment(new DeviceReset);

}  // namespace
