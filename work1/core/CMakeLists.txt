add_library(work1_core INTERFACE)
target_include_directories(work1_core INTERFACE include)
target_link_libraries(work1_core INTERFACE CUDA::cudart_static)
