# for output debug info
export NVSHMEM_DEBUG_SUBSYS=ALL

# for building examples and tests
export NVSHMEM_BUILD_EXAMPLES=1
export NVSHMEM_BUILD_TESTS=1

# disable unsupported features
export NVSHMEM_DISABLE_CUDA_VMM=true
export NVSHMEM_DISABLE_MNNVL=true
export NVSHMEM_USE_GDRCOPY=0
export NVSHMEM_NVTX=0

# set install path
SCRIPT_DIR=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
export NVSHMEM_PREFIX=${SCRIPT_DIR}/build-install

# for building mpi support
export NVSHMEM_MPI_SUPPORT=1

# for building ibrc feature
export NVSHMEM_IBRC_SUPPORT=1

# for building ibgda feature
export NVSHMEM_IBGDA_SUPPORT=1
