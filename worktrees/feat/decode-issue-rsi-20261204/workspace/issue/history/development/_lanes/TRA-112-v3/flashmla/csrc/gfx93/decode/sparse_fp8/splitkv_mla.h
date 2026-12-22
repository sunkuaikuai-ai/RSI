#pragma once

#include "params.h"

namespace gfx93::decode::sparse_fp8 {

template<ModelType MODEL_TYPE, int NUM_HEADS>
void run_flash_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams &params);

template<ModelType MODEL_TYPE, int NUM_HEADS>
void run_flash_fixed_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams &params);

void run_flash_model1_h64_opt_kernel(const SparseAttnDecodeParams &params, int mode);

struct Model1Sq6UnionArgs {
    int* main_ids;
    uint8_t* main_masks;
    int* main_lens;
    int main_cap;
    int* extra_ids;
    uint8_t* extra_masks;
    int* extra_lens;
    int extra_cap;
    int num_reqs;
    int flat_mode;
};

void run_flash_model1_h64_sq6_kernel(const SparseAttnDecodeParams &params, const Model1Sq6UnionArgs &u, int variant);

}
