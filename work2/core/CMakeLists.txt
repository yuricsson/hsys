add_library(work2_core STATIC src/matmul.cu)
add_library(hsys::work2_core ALIAS work2_core)

target_include_directories(work2_core PUBLIC include)
target_compile_features(work2_core PUBLIC cxx_std_20 cuda_std_20)
# Data<AtomT> and HSYS_CUDA_CHECK come from the first practical work.
target_link_libraries(work2_core PUBLIC hsys::work1_core CUDA::cudart)
