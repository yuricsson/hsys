#include <cuda_runtime.h>
#include <gtest/gtest.h>

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    // Уничтожение контекста позволяет compute-sanitizer сообщить об утечках.
    cudaDeviceReset();
    return result;
}
