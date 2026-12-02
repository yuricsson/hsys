add_library(work3_core STATIC src/matmul_shmem.cu)
target_include_directories(work3_core PUBLIC include)
target_link_libraries(work3_core PUBLIC work2_naive)
