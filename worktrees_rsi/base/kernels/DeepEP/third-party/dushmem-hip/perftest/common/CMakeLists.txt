add_library(nvshmem_perftest_helper STATIC utils.cu)

set_target_properties(nvshmem_perftest_helper PROPERTIES
POSITION_INDEPENDENT_CODE ON
CXX_STANDARD_REQUIRED ON
HIP_STANDARD_REQUIRED ON
CXX_STANDARD 11
HIP_STANDARD 11
COMPILE_OPTIONS "-fgpu-rdc"
LINK_FLAGS "-fgpu-rdc"
)

set_source_files_properties(utils.cu PROPERTIES LANGUAGE HIP)

target_include_directories(nvshmem_perftest_helper
                           PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(nvshmem_perftest_helper PUBLIC hip::host)
# if(NVSHMEM_TEST_STATIC_LIB)
# target_link_libraries(nvshmem_perftest_helper PUBLIC nvshmem)
# else()
target_link_libraries(nvshmem_perftest_helper PUBLIC nvshmem_host nvshmem_device)
# endif()
target_compile_features(nvshmem_perftest_helper PUBLIC cxx_std_11 hip_std_11)

if(NVSHMEM_SHMEM_SUPPORT)
  target_compile_definitions(nvshmem_perftest_helper PUBLIC NVSHMEMTEST_SHMEM_SUPPORT)
  target_include_directories(nvshmem_perftest_helper PUBLIC SHMEM_INCLUDE)
endif()

if(NVSHMEM_MPI_SUPPORT)
   target_compile_definitions(nvshmem_perftest_helper PUBLIC NVSHMEMTEST_MPI_SUPPORT)
   target_include_directories(nvshmem_perftest_helper PUBLIC $<BUILD_INTERFACE:${MPI_CXX_INCLUDE_DIRS}>)
endif()

target_compile_options(nvshmem_perftest_helper
PRIVATE $<$<CONFIG:Debug>:-O3;-gdwarf-4;>
$<$<AND:$<BOOL:${NVSHMEM_VERBOSE}>,$<COMPILE_LANGUAGE:HIP>>:--verbose>
$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Debug>>:-O3;-gdwarf-4;-G>
)
