#include "hip/hip_runtime.h"
/*
 * Copyright (c) 2018-2020, NVIDIA CORPORATION.  All rights reserved.
 *
 * NVIDIA CORPORATION and its licensors retain all intellectual property
 * and proprietary rights in and to this software, related documentation
 * and any modifications thereto.  Any use, reproduction, disclosure or
 * distribution of this software and related documentation without an express
 * license agreement from NVIDIA CORPORATION is strictly prohibited.
 *
 * See COPYRIGHT.txt for license information
 */

#include <stdio.h>
#include <assert.h>
#include <string.h>
#include <getopt.h>
#include <hip/hip_runtime.h>
#include <hip/hip_runtime.h>
#include "utils.h"

#define DEFAULT_ITERS 10
#define DEFAULT_MIN_MSG_SIZE 1
#define DEFAULT_MAX_MSG_SIZE 128 * 1024 * 1024

typedef enum { PUSH = 0, PULL = 1 } putget_dir_t;

__global__ void test_kernel(void *data_d_local, long long int ncycles) {
    long long int sclk = clock64();
    long long int cyc = 0;
    while (cyc < ncycles) {
        cyc = clock64() - sclk;
    }
    *(long long int *)data_d_local = cyc;
}

int lat(void *data_d, void *data_d_local, size_t sizeBytes, int pe, int iter, putget_dir_t dir,
        hipStream_t strm, hipEvent_t sev, hipEvent_t eev, float *ms1, float *ms2, int ng, int nb,
        long long int ncycles, bool enable_ibgda) {
    int status = 0;
    int peer = !pe;

    if (dir == PUSH) {
        CUDA_CHECK(hipEventRecord(sev, strm));
        for (int i = 0; i < iter; i++) {
            test_kernel<<<ng, nb, 0, strm>>>(data_d_local, ncycles);
            nvshmemx_putmem_on_stream((void *)data_d, (void *)data_d_local, sizeBytes, peer, strm);
        }
        CUDA_CHECK(hipEventRecord(eev, strm));
        CUDA_CHECK(hipEventSynchronize(eev));
        CUDA_CHECK(hipEventElapsedTime(ms1, sev, eev));

        CUDA_CHECK(hipEventRecord(sev, strm));
        if (!enable_ibgda) {
            for (int i = 0; i < iter; i++) {
                test_kernel<<<ng, nb, 0, strm>>>(data_d_local, ncycles);
                CUDA_CHECK(hipStreamSynchronize(strm));
                nvshmem_putmem((void *)data_d, (void *)data_d_local, sizeBytes, peer);
            }
        }
        CUDA_CHECK(hipEventRecord(eev, strm));
        CUDA_CHECK(hipEventSynchronize(eev));
        CUDA_CHECK(hipEventElapsedTime(ms2, sev, eev));
    } else {
        CUDA_CHECK(hipEventRecord(sev, strm));
        for (int i = 0; i < iter; i++) {
            nvshmemx_getmem_on_stream((void *)data_d_local, (void *)data_d, sizeBytes, peer, strm);
            test_kernel<<<ng, nb, 0, strm>>>(data_d_local, ncycles);
        }
        CUDA_CHECK(hipEventRecord(eev, strm));
        CUDA_CHECK(hipEventSynchronize(eev));
        CUDA_CHECK(hipEventElapsedTime(ms1, sev, eev));

        CUDA_CHECK(hipEventRecord(sev, strm));
        if (!enable_ibgda) {
            for (int i = 0; i < iter; i++) {
                nvshmem_getmem((void *)data_d_local, (void *)data_d, sizeBytes,
                               peer);  // shmem_getmem is blocking, so nvshmem_quiet is not needed
                test_kernel<<<ng, nb, 0, strm>>>(data_d_local, ncycles);
            }
        }
        CUDA_CHECK(hipEventRecord(eev, strm));
        CUDA_CHECK(hipEventSynchronize(eev));
        CUDA_CHECK(hipEventElapsedTime(ms2, sev, eev));
    }

    return status;
}

bool check_ibgda_options(const char* name) {
    bool ret = false;
    const char* env_value = (const char *)getenv(name);
    bool provided = (env_value != NULL);

    if (provided &&
        (env_value[0] == '0' || env_value[0] == 'N' || env_value[0] == 'n' || env_value[0] == 'F' || env_value[0] == 'f')) {
        ret = false;
    } else if (provided) {
        ret = true;
    } else {
        ret = false;
    }

    return ret;
}

/* atol() + optional scaled suffix recognition: 1K, 2M, 3G, 1T */
static inline int atol_scaled(const char *str, size_t *out) {
    int scale, n;
    double p = -1.0;
    char f;
    n = sscanf(str, "%lf%c", &p, &f);

    if (n == 2) {
        switch (f) {
            case 'k':
            case 'K':
                scale = 10;
                break;
            case 'm':
            case 'M':
                scale = 20;
                break;
            case 'g':
            case 'G':
                scale = 30;
                break;
            case 't':
            case 'T':
                scale = 40;
                break;
            default:
                return 1;
        }
    } else if (p < 0) {
        return 1;
    } else
        scale = 0;

    *out = (size_t)ceil(p * (1lu << scale));
    return 0;
}

int main(int argc, char *argv[]) {
    int status = 0;
    int mype, npes;
    char *data_d = NULL, *data_d_local = NULL;
    uint64_t *size_array = NULL;
    double *offs_latency_array = NULL;
    double *ons_latency_array = NULL;
    int num_entries;
    int i;
    bool enable_ibgda;

    putget_dir_t dir = PUSH;
    size_t iter = DEFAULT_ITERS;
    size_t min_msg_size = DEFAULT_MIN_MSG_SIZE;
    size_t max_msg_size = DEFAULT_MAX_MSG_SIZE;

    size_t nb = 1, nt = 64;
    size_t ncycles = 1;

    init_wrapper(&argc, &argv);

    mype = nvshmem_my_pe();
    npes = nvshmem_n_pes();

    if (npes != 2) {
        fprintf(stderr, "This test requires exactly two processes \n");
        status = -1;
        goto finalize;
    }

    while (1) {
        int c;
        c = getopt(argc, argv, "s:S:n:d:b:t:c:h");
        if (c == -1) break;

        switch (c) {
            case 's':
                atol_scaled(optarg, &min_msg_size);
                break;
            case 'S':
                atol_scaled(optarg, &max_msg_size);
                break;
            case 'n':
                atol_scaled(optarg, &iter);
                break;
            case 'd':
                atol_scaled(optarg, (size_t *)&dir);
                break;
            case 'b':
                atol_scaled(optarg, &nb);
                break;
            case 't':
                atol_scaled(optarg, &nt);
                break;
            case 'c':
                atol_scaled(optarg, &ncycles);
                break;
            default:
            case 'h':
                printf(
                    "-n [Iterations] -S [Max message size] -s [Min message size] -d [Direction of copy : PUSH(0) or PULL(1)] -b [# blocks] \
                 -t [# threads] -c [# cycles to wait in the the kernel]\n");
                goto finalize;
        }
    }

    enable_ibgda = check_ibgda_options("NVSHMEM_IB_ENABLE_IBGDA");

    num_entries = floor(std::log2((float)max_msg_size)) - floor(std::log2((float)min_msg_size)) + 1;
    size_array = (uint64_t *)calloc(sizeof(uint64_t), num_entries);
    if (!size_array) {
        status = -1;
        goto finalize;
    }

    offs_latency_array = (double *)calloc(sizeof(double), num_entries);
    if (!offs_latency_array) {
        status = -1;
        goto finalize;
    }

    ons_latency_array = (double *)calloc(sizeof(double), num_entries);
    if (!ons_latency_array) {
        status = -1;
        goto finalize;
    }

    data_d = (char *)nvshmem_malloc(max_msg_size);
    if (data_d == NULL) {
        status = -1;
        goto finalize;
    }
    CUDA_CHECK(hipMemset(data_d, 0, max_msg_size));

    data_d_local = (char *)nvshmem_malloc(max_msg_size);
    if (data_d_local == NULL) {
        status = -1;
        goto finalize;
    }
    CUDA_CHECK(hipMemset(data_d_local, 0, max_msg_size));

    hipStream_t strm;
    CUDA_CHECK(hipStreamCreateWithFlags(&strm, hipStreamNonBlocking));

    CUDA_CHECK(hipDeviceSynchronize());

    if (mype == 0) {
        float ms1, ms2;
        hipEvent_t sev, eev;
        CUDA_CHECK(hipEventCreate(&sev));
        CUDA_CHECK(hipEventCreate(&eev));
        i = 0;
        for (size_t size = min_msg_size; size <= max_msg_size; size *= 2) {
            size_array[i] = size;
            lat(data_d, data_d_local, size, mype, iter, dir, strm, sev, eev, &ms1, &ms2, nb, nt,
                ncycles, enable_ibgda);
            ons_latency_array[i] = ms1 / iter * 1000;
            offs_latency_array[i] = ms2 / iter * 1000;
            i++;
        }

        print_table_basic("Stream_Latency", "with _on_stream", "size (Bytes)", "latency", "us", '-',
                          size_array, ons_latency_array, i);
        if (!enable_ibgda) {
            print_table_basic("Stream_Latency", "without _on_stream", "size (Bytes)", "latency", "us",
                '-', size_array, offs_latency_array, i);
        } else {
            printf("\n#Stream_Latency without _on_stream is not supported when using IBGDA\n\n");
        }

        CUDA_CHECK(hipEventDestroy(sev));
        CUDA_CHECK(hipEventDestroy(eev));

        nvshmem_barrier_all();

    } else {
        nvshmem_barrier_all();
    }

finalize:
    CUDA_CHECK(hipStreamDestroy(strm));

    if (data_d) nvshmem_free(data_d);
    if (size_array) free(size_array);
    if (ons_latency_array) free(ons_latency_array);
    if (offs_latency_array) free(offs_latency_array);

    if (data_d_local) nvshmem_free(data_d_local);

    finalize_wrapper();

    return status;
}
