from pathlib import Path
d=Path('flashmla/csrc/gfx93/decode/sparse_fp8')
s=Path('sq6_final0.txt').read_text().replace('namespace gfx93::decode::sparse_fp8::sq6 {','#include <ATen/ATen.h>\nnamespace gfx93::decode::sparse_fp8::sq6 {',1)
a=s.index('template<int Groups>\n__device__ __forceinline__ void lds_barrier')
s=s[:a]+'''// Publish one slot per request, bank and physical token. Hash collisions
// keep their own slots, so equality of a hash alone never aliases KV data.
template<bool Flat>
__global__ void sq6_token_owners(SparseAttnDecodeParams p, int* owners) {
    __shared__ unsigned long long table[2048];
    for (int i=threadIdx.x; i<2048; i+=blockDim.x) table[i]=~0ull;
    __syncthreads();
    const int req=blockIdx.y;
    const bool extra=blockIdx.x;
    const int width=extra ? 512 : 128;
    for (int j=threadIdx.x; j<6*width; j+=blockDim.x) {
        const int q=j/width, k=j%width, b=Flat ? req*6+q : req;
        const int* lengths=extra ? p.extra_topk_length : p.topk_length;
        const int* indices=extra ? p.extra_indices : p.indices;
        const int64_t bs=extra ? p.stride_extra_indices_b : p.stride_indices_b;
        const int64_t qs=extra ? p.stride_extra_indices_s_q : p.stride_indices_s_q;
        int slot=(req*6+q)*640+(extra ? 128 : 0)+k;
        const int token=(!lengths || k<lengths[b]) ? indices[b*bs+(Flat ? 0 : q*qs)+k] : -1;
        int owner=-1;
        if (token>=0) {
            const unsigned h=(unsigned(token)*2654435761u)>>21;
            unsigned long long entry=(static_cast<unsigned long long>(token)<<32)|unsigned(slot);
            unsigned long long old=atomicCAS(&table[h],~0ull,entry);
            owner=(unsigned(old>>32)==unsigned(token)) ? int(old) : slot;
        }
        owners[slot]=owner;
    }
}

template<bool Flat>
__global__ void sq6_pack_unique(SparseAttnDecodeParams p, const int* owners, Element* packed) {
    const int t=blockIdx.x*4+(threadIdx.x>>6), req=blockIdx.y;
    if (t>=6*640) return;
    const int slot=req*6*640+t;
    if (owners[slot]!=slot) return;
    const int q=t/640, k=t%640, b=Flat ? req*6+q : req;
    const bool e=k>=128;
    const int64_t bs=e ? p.stride_extra_indices_b : p.stride_indices_b;
    const int64_t qs=e ? p.stride_extra_indices_s_q : p.stride_indices_s_q;
    const int tok=(e ? p.extra_indices : p.indices)[b*bs+(Flat ? 0 : q*qs)+k-(e ? 128 : 0)];
    KvAddrHelper cache;
    cache.init(p,e);
    const uint8_t *data,*scale;
    cache.token_ptrs(tok,data,scale);
    const int col=(threadIdx.x&63)*8;
    auto dst=packed+int64_t(slot)*512+col;
    if (col>=448) {
        *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(data+448+2*(col-448));
    } else {
        const uint2 v=*reinterpret_cast<const uint2*>(data+col);
        const float sf=__uint_as_float(unsigned(scale[col>>6])<<23);
        Element values[8];
        dequant_fp8x4_rtz(v.x,sf,values[0],values[1],values[2],values[3]);
        dequant_fp8x4_rtz(v.y,sf,values[4],values[5],values[6],values[7]);
        __builtin_memcpy(dst,values,16);
    }
}

'''+s[a:]
s=s.replace('flash_sq6_shared_kv(const SparseAttnDecodeParams params)', 'flash_sq6_shared_kv(const SparseAttnDecodeParams params, const int* owners, const Element* packed)')
a=s.index('    constexpr int Chunks =')
b=s.index('        auto acc_s =',a)
s=s[:a]+'''    const int* row_owners=owners+(req*6+pair)*640;
    for (int blk=start_block; blk<end_block; ++blk) {
        const bool e=blk>=num_orig_blocks;
        const int pos=(e ? blk-num_orig_blocks : blk)*64 + loc_warp*16+(lane_idx&15);
        const int token=pos<(e ? extra_len : topk_len) ? row_owners[(e ? 128 : 0)+pos] : -1;
        const Element* src=packed+int64_t(max(0,token))*512+col_idx*16;
'''+s[b:]
a=s.index('            #pragma unroll\n            for (int j',s.index('        auto store_half ='))
b=s.index('                if constexpr (Groups == 1)',a)
s=s[:a]+'''            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                const int k=offset+chunk;
                uint4 words[2]={};
                if(token>=0) {
                    const auto* v=reinterpret_cast<const uint4*>(src+k*64);
                    words[0]=v[0]; words[1]=v[1];
                }
                Element frag[16];
                __builtin_memcpy(frag,words,32);
'''+s[b:]
for g in (1,2):
 s=s.replace('        if constexpr (Groups == '+str(g)+') {\n            if (blk + 1 < end_block) fetch(blk + 1, tile);\n        }\n','')
(d/'sq6_shared.cuh').write_text(s)
p=d/'splitkv_mla.cuh';s=Path('splitkv_final0.txt').read_text();a=s.index('            const bool broadcast =');b=s.index('            CHECK_CUDA_KERNEL_LAUNCH();',a)
s=s[:a]+'''            auto opts=at::TensorOptions().device(at::kCUDA);
            auto ids=at::empty({requests,6,640},opts.dtype(at::kInt));
            auto payload=at::empty({requests,6,640,512},opts.dtype(at::kBFloat16));
            int* owners=ids.data_ptr<int>();
            auto* packed=reinterpret_cast<cutlass::bfloat16_t*>(payload.data_ptr());
            auto index=flat ? sq6::sq6_token_owners<true> : sq6::sq6_token_owners<false>;
            index<<<dim3(2,requests),256,0,params.stream>>>(params,owners);
            CHECK_CUDA_KERNEL_LAUNCH();
            auto gather=flat ? sq6::sq6_pack_unique<true> : sq6::sq6_pack_unique<false>;
            gather<<<dim3(960,requests),256,0,params.stream>>>(params,owners,packed);
            CHECK_CUDA_KERNEL_LAUNCH();
            auto fn=flat ? sq6::flash_sq6_shared_kv<true,1> : sq6::flash_sq6_shared_kv<false,1>;
            fn<<<dim3(4,6,requests*params.fixed_num_splits),256,32768,params.stream>>>(params,owners,packed);
'''+s[b:];p.write_text(s)
