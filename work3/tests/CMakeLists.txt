set(work2_tests_dir "${PROJECT_SOURCE_DIR}/work2/tests")
add_executable(work3_tests
    "${work2_tests_dir}/src/main.cpp"
    "${work2_tests_dir}/src/test_matmul.cpp"
    "${work2_tests_dir}/src/test_matrix.cpp"
    test_strategy.cpp)
target_include_directories(work3_tests PRIVATE "${work2_tests_dir}/include")
target_link_libraries(work3_tests PRIVATE work3_core hsys_eigen GTest::gtest)

include(GoogleTest)
gtest_discover_tests(work3_tests TEST_PREFIX "work3." DISCOVERY_MODE PRE_TEST)
