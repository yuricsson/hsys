add_library(work1_core STATIC src/vecadd.cu)
add_library(hsys::work1_core ALIAS work1_core)

target_include_directories(work1_core PUBLIC include)
target_compile_features(work1_core PUBLIC cxx_std_20 cuda_std_20)
target_link_libraries(work1_core PUBLIC CUDA::cudart)
