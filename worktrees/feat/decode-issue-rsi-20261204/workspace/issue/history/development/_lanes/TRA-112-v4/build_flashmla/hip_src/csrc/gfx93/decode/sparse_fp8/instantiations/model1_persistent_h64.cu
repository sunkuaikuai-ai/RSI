#include "../splitkv_mla.cuh"
#include "../model1_h64_opt.cuh"

namespace gfx93::decode::sparse_fp8 {

template void run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::MODEL1, 64>(const SparseAttnDecodeParams &params);
template void run_flash_fixed_splitkv_mla_fp8_sparse_kernel<ModelType::MODEL1, 64>(const SparseAttnDecodeParams &params);

void run_flash_model1_h64_opt_kernel(const SparseAttnDecodeParams &params, int mode) {
    model1_opt::launch_model1_h64_4wave_headshare(params, mode);
}

void run_flash_model1_h64_sq6_kernel(const SparseAttnDecodeParams &params, const Model1Sq6UnionArgs &u, int variant) {
    model1_opt::Sq6UnionMeta m{
        u.main_ids, u.main_masks, u.main_lens, u.main_cap,
        u.extra_ids, u.extra_masks, u.extra_lens, u.extra_cap,
        u.num_reqs, u.flat_mode
    };
    model1_opt::launch_model1_h64_sq6(params, m, variant);
}

}
