add_library(work2_naive STATIC src/matmul.cu)
target_include_directories(work2_naive PUBLIC include)
target_compile_features(work2_naive PUBLIC cxx_std_20 cuda_std_20)
target_link_libraries(work2_naive PUBLIC hsys::work1_core CUDA::cudart)

add_library(work2_core STATIC src/matrix_product.cu)
add_library(hsys::work2_core ALIAS work2_core)
target_link_libraries(work2_core PUBLIC work2_naive)
