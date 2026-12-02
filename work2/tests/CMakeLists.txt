add_executable(work2_tests
  src/test_matrix.cpp
  src/test_matmul.cpp
  # Shared with work1: resets the device so that leaks can be reported.
  ${PROJECT_SOURCE_DIR}/work1/tests/src/test_environment.cpp)

target_include_directories(work2_tests PRIVATE include)
target_link_libraries(work2_tests
  PRIVATE hsys::work2_core Eigen3::Eigen GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(work2_tests DISCOVERY_MODE PRE_TEST)
