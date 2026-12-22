// The code generator packs adjacent FP32 lanes into the low/high BF16 halves.
// Use the actual device pass, including when cross-compiling on a different host.
#if defined(__gfx936__)
template <bool Saturate>
__device__ __forceinline__ unsigned int tl_gfx936_bf16_pair(float lo, float hi) {
  static_assert(!Saturate, "only the non-saturating TileLang cast is supported");
  unsigned int a = __builtin_bit_cast(unsigned short, __float2bfloat16(lo));
  unsigned int b = __builtin_bit_cast(unsigned short, __float2bfloat16(hi));
  return a | (b << 16);
}
// Compatibility shim for the code generator shipped in g75c22f.
#define __builtin_hcu_cvt_pk_bf16_f32(lo, hi, sat) \
  tl_gfx936_bf16_pair<sat>((lo), (hi))
#endif
