add_library(work2_core STATIC src/matmul.cu)
target_include_directories(work2_core PUBLIC include)
target_link_libraries(work2_core PUBLIC work1_core)
