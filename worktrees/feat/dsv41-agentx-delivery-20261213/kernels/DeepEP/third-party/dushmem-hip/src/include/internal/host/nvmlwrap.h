#ifndef NVML_WRAP_H
#define NVML_WRAP_H

#include <hip/hip_runtime.h>
#include <rocm_smi/rocm_smi.h>

/* Copied from CUDA 12.4 NVML header. */
#if 1 // ((NVML_API_VERSION < 12) || (CUDA_VERSION < 12040))

#ifndef NVML_GPU_FABRIC_STATE_COMPLETED
#define NVML_GPU_FABRIC_STATE_COMPLETED 3
#endif

#ifndef nvmlGpuFabricInfo_v2
#define nvmlGpuFabricInfo_v2 (unsigned int)(sizeof(nvmlGpuFabricInfo_v2_t) | (2 << 24U))
#endif

#ifndef NVML_GPU_FABRIC_UUID_LEN
#define NVML_GPU_FABRIC_UUID_LEN 16
#endif

typedef unsigned char nvmlGpuFabricState_t;
typedef struct {
    unsigned int version;  //!< Structure version identifier (set to \ref nvmlGpuFabricInfo_v2)
    unsigned char
        clusterUuid[NVML_GPU_FABRIC_UUID_LEN];  //!< Uuid of the cluster to which this GPU belongs
    rsmi_status_t
        status;  //!< Error status, if any. Must be checked only if state returns "complete".
    unsigned int cliqueId;       //!< ID of the fabric clique to which this GPU belongs
    nvmlGpuFabricState_t state;  //!< Current state of GPU registration process
    unsigned int healthMask;     //!< GPU Fabric health Status Mask
} nvmlGpuFabricInfo_v2_t;

typedef nvmlGpuFabricInfo_v2_t nvmlGpuFabricInfoV_t;
#endif
/* end NVML Header defs. */

struct nvml_function_table {
    rsmi_status_t (*rsmi_init)(uint64_t init_flags);
    rsmi_status_t (*rsmi_shut_down)(void);
    rsmi_status_t (*rsmi_dev_pci_id_get)(uint32_t dv_ind, uint64_t *bdfid);
    rsmi_status_t (*rsmi_is_P2P_accessible)(uint32_t dv_ind_src, uint32_t dv_ind_dst, bool *accessible);
    // rsmi_status_t (*nvmlDeviceGetGpuFabricInfoV)(nvmlDevice_t device, nvmlGpuFabricInfoV_t *info); //TODO
};

int nvshmemi_nvml_ftable_init(struct nvml_function_table *nvml_ftable, void **nvml_handle);
void nvshmemi_nvml_ftable_fini(struct nvml_function_table *nvml_ftable, void **nvml_handle);

#endif
