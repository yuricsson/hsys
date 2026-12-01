add_library(work2_naive STATIC src/matmul.cu)
target_include_directories(work2_naive PUBLIC include)
target_link_libraries(work2_naive PUBLIC work1_core)

add_library(work2_core STATIC src/matrix_product.cu)
target_link_libraries(work2_core PUBLIC work2_naive)
