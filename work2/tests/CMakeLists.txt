add_executable(work2_tests src/main.cpp src/test_matmul.cpp src/test_matrix.cpp)
target_include_directories(work2_tests PRIVATE include)
target_link_libraries(work2_tests PRIVATE work2_core hsys_eigen GTest::gtest)

include(GoogleTest)
gtest_discover_tests(work2_tests DISCOVERY_MODE PRE_TEST)
