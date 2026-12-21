// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quokka SM70. Точный деквант WNA16 внутри плитки GEMM на длинном префилле.
#include "dense_tiled_hmma.cuh"
#include "wna16_common.cuh"
namespace onecat::sm70::dense_detail {
template <int B, int G, bool Z> struct QuokkaTag {};

template <int B, int G, bool Z> struct TileBLoader<QuokkaTag<B, G, Z>> {
    using Word = typename std::conditional<B == 4, unsigned, uint2>::type;
    const Word* raw;
    const half* scale;
    const half* zero;
    int pitch, row, phase, pos;
    Word codes[4];
    float s[32/G], z[32/G];

    __device__ __forceinline__ void init(const ResolvedWeightTile& tile, int wt, int kh,
                                         int lane, int k, int start, int, int, int) {
        const int col = qpn8_col_from_lane(lane);
        row = wt * 32 + col;
        phase = kh;
        pos = swiz32(row);
        pitch = tile.local_n;
        const int r = tile.local_row0 + col;
        raw = static_cast<const Word*>(tile.codes) +
              ((r >> 5) * (k >> 3) + start * 8 + kh * 4) * 32 + col;
        scale = static_cast<const half*>(tile.scales) + r;
        if constexpr (Z) zero = static_cast<const half*>(tile.zeros) + r;
    }
    __device__ __forceinline__ void prefetch(int step, int abs_k64, int, int) {
#pragma unroll
        for (int j = 0; j < 4; ++j) codes[j] = __ldg(raw + step * 256 + j * 32);
#pragma unroll
        for (int j = 0; j < 32/G; ++j) {
            const int at = ((abs_k64*64+phase*32)/G+j)*pitch;
            s[j] = __half2float(__ldg(scale+at));
            if constexpr (Z) z[j] = __half2float(__ldg(zero+at));
            else z[j] = 0;
        }
    }
    __device__ __forceinline__ void store_smem(half (&slab)[2][128][32], int, int, int) const {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 h0,h1,h2,h3;
            if constexpr (B==4) wna16_detail::dequant_u4x8_qpn_to_h2<!Z>(codes[j],h0,h1,h2,h3);
            else wna16_detail::dequant_u8x8_to_h2<!Z>(codes[j],h0,h1,h2,h3);
            const uint4 v=wna16_detail::pack_dequant8_f32_to_u4<Z>(h0,h1,h2,h3,s[j*8/G],z[j*8/G]);
            *reinterpret_cast<uint4*>(&slab[phase][row][(j^pos)*8])=v;
        }
    }
    static __device__ __forceinline__ float epilogue_scale(float) {return 1.f;}
};

template<int B, int G, bool Z>
static void run(const OnecatGemmWna16Desc* d, half* out, cudaStream_t stream) {
    MultiWeightPod mw{};
    mw.codes[0]=d->qweight; mw.scales[0]=d->scales; mw.zeros[0]=d->qzeros;
    mw.global_scales[0]=1.f; mw.w_n[0]=mw.w_end[0]=mw.total_n=d->n;
    mw.num_weights=1; mw.block_k=G; mw.block_n=B; mw.zp_mode=Z?2:0;
    MultiOutPod mo{};
    mo.num_outs=1;mo.outs[0]=out;mo.out_n[0]=mo.out_end[0]=d->n;
    dense_tiled_hmma_sm70_kernel<QuokkaTag<B,G,Z>,64,kEpiStandard,4>
        <<<dim3(d->n/128,d->m/64),256,0,stream>>>(
          static_cast<const half*>(d->input),mw,mo,nullptr,nullptr,DirectPushMailbox{},d->m,d->n,d->k,1);
}

OnecatStatus quokka_register_prefill(const OnecatGemmWna16Desc* d, int g, half* out,
                                     cudaStream_t stream) {
    if (g==16) run<8,16,true>(d,out,stream);
    else if (d->bits==4) run<4,32,true>(d,out,stream);
    else run<8,32,false>(d,out,stream);
    return check_kernel_launch("quokka_register_prefill");
}
}  // namespace onecat::sm70::dense_detail
