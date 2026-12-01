add_executable(work1_tests
  src/test_data.cpp
  src/test_environment.cpp
  src/test_vector.cpp
  src/test_vecadd.cpp)

target_link_libraries(work1_tests
  PRIVATE hsys::work1_core Eigen3::Eigen GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(work1_tests DISCOVERY_MODE PRE_TEST)
