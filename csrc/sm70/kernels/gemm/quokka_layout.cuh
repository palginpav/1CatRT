#if defined(LLR_QUOKKA_VEC)
// Целая строка MLP без bias. Загружаем сразу восемь пар. Арифметика — в FP32.
__global__ __launch_bounds__(256, 3) void quokka_silu_vec8(
    const uint4* __restrict__ gu, uint4* __restrict__ out, int vectors) {
  constexpr int width = 4352 / 8;
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= vectors) return;
  const int k = i + i / width * width;
  uint4 gate = __ldcs(gu+k);
  const uint4 up = __ldcs(gu+k+width);
  auto* g = reinterpret_cast<half*>(&gate);
  const auto* u = reinterpret_cast<const half*>(&up);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    g[j] = __float2half_rn(silu_f32(__half2float(g[j])) * __half2float(u[j]));
  out[i] = gate;
}
#endif
// Путь полного шага Quokka. Из [N/32,K/8,32] сразу в [K,N].
// Та же деквантизация FP32, что при распаковке в строках по K.
template<int bits,int group,bool has_zero>
__global__ void quokka_kn(const void* __restrict__ q, const half* __restrict__ sc,
                          const half* __restrict__ zp, half* __restrict__ dst,
                          int n, int k) {
  const int c = blockIdx.x * 32 + (threadIdx.x & 31);
  const int j = blockIdx.y * 8 + (threadIdx.x >> 5);
  const int g = j / (group / 8) * n + c;
  const int index = (blockIdx.x * (k / 8) + j) * 32 + (threadIdx.x & 31);
  half2 a,b,d,e;
  if constexpr(bits==8) {
    const uint2 w = __ldcs(static_cast<const uint2*>(q)+index);
    dequant_u8x8_to_h2<!has_zero>(w,a,b,d,e);
  } else {
    const uint32_t w = __ldcs(static_cast<const uint32_t*>(q)+index);
    dequant_u4x8_qpn_to_h2<!has_zero>(w,a,b,d,e);
  }
  const float z=has_zero?__half2float(__ldg(zp+g)):0.f;
  const uint4 x = pack_dequant8_f32_to_u4<has_zero>(a,b,d,e,__half2float(__ldg(sc+g)),z);
  const auto* v = reinterpret_cast<const half*>(&x);
#pragma unroll
  for (int l=0;l<8;++l) dst[(j*8+l)*n+c]=v[l];
}

#if defined(LLR_QUOKKA_PERM)
// Плитка 64x64. Внутри пары строк меняем местами элементы 2x2,
// а пары колонок транспонируем через разделяемую память с шагом 33.
__global__ void quokka_mk_km(const uint4* __restrict__ av, uint4* __restrict__ bv,
                             int m, int k) {
  const auto* a = reinterpret_cast<const unsigned*>(av);
  auto* b = reinterpret_cast<unsigned*>(bv);
  __shared__ unsigned buf[2][32][33];
  const int c=threadIdx.x&31, y=threadIdx.x>>5;
#pragma unroll
  for (int j=0;j<32;j+=8) {
    const int r=y+j;
    const int src=(blockIdx.y*32+r)*k+blockIdx.x*32+c;
    const unsigned p=__ldcs(a+src);
    const unsigned q=__ldcs(a+src+k/2);
    buf[0][r][c]=__byte_perm(p,q,0x5410);
    buf[1][r][c]=__byte_perm(p,q,0x7632);
  }
  __syncthreads();
#pragma unroll
  for (int j=0;j<32;j+=8) {
    const int r=y+j;
    const int dst=(blockIdx.x*32+r)*m+blockIdx.y*32+c;
    b[dst]=buf[0][c][r];
    b[dst+m/2]=buf[1][c][r];
  }
}
#else
// Каждая нить загружает восемь половинных чисел и записывает восемь.
// Шаг 9 uint4 устраняет наложение банков при чтении колонок.
__global__ void quokka_mk_km(const uint4* __restrict__ a, uint4* __restrict__ b,
                             int m, int k) {
  __shared__ uint4 buf[64][9];
  const int lane=threadIdx.x&7, row=threadIdx.x>>3;
#pragma unroll
  for(int t=0;t<2;++t) {
    const int r=row+32*t;
    buf[r][lane]=a[(blockIdx.y*64+r)*(k/8)+blockIdx.x*8+lane];
  }
  __syncthreads();
#pragma unroll
  for(int t=0;t<2;++t) {
    const int r=row+32*t;
    uint4 out;
#pragma unroll
    for(int i=0;i<8;++i)
      reinterpret_cast<half*>(&out)[i]=reinterpret_cast<half*>(&buf[lane*8+i][r/8])[r%8];
    b[(blockIdx.x*64+r)*(m/8)+blockIdx.y*8+lane]=out;
  }
}

#endif

struct QuokkaPlan {
  cublasLtMatmulDesc_t op=nullptr;
  cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
  cublasLtMatmulAlgo_t algo{};
  ~QuokkaPlan() {
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }
  bool init(cublasLtHandle_t lt,int n,int k,int m,bool nt) {
    const cublasOperation_t tb=nt ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int tile=nt ? 23 : 20, sk=1;
    const unsigned red=CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulHeuristicResult_t ck{};
    return lt &&
        !cublasLtMatrixLayoutCreate(&a,CUDA_R_16F,n,k,n) &&
        !cublasLtMatrixLayoutCreate(&b,CUDA_R_16F,nt?m:k,nt?k:m,nt?m:k) &&
        !cublasLtMatrixLayoutCreate(&c,CUDA_R_16F,n,m,n) &&
        !cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F) &&
        !cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)) &&
        !cublasLtMatmulAlgoInit(lt,CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16F,
                                CUDA_R_16F,CUDA_R_16F,CUDA_R_16F,21,&algo) &&
        !cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile)) &&
        !cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&sk,sizeof(sk)) &&
        !cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&red,sizeof(red)) &&
        !cublasLtMatmulAlgoCheck(lt,op,a,b,c,c,&algo,&ck) && !ck.state && !ck.workspaceSize;
  }
};

static OnecatStatus quokka_layout(OnecatSession sess, const OnecatGemmWna16Desc* d,
                                  cudaStream_t stream, bool& handled) {
  const int n=d->n,k=d->k,m=d->m;
  const bool sw=d->fuse_silu_mul;
  handled=false;
  const bool zero_fp16=d->qzeros && d->zeros_are_fp16 && d->has_zero_point;
  const bool g16=d->bits==8 && d->group_size==16 && zero_fp16;
  const bool g32w4=d->bits==4 && d->group_size==32 && zero_fp16;
  const bool g32w8=d->bits==8 && d->group_size==32 && !d->has_zero_point && !d->qzeros;
  if (!sess || m!=8192 || !(g16 || g32w4 || g32w8) ||
      d->layout!=ONECAT_LAYOUT_AWQ_QPN || d->bias || !d->workspace ||
      !((k==5120 && n==8704 && sw) ||
        (k==5120 && (n==4096 || n==3584) && !sw) ||
        (n==5120 && (k==4352 || k==1536) && !sw)) ||
      ((reinterpret_cast<uintptr_t>(d->input)|reinterpret_cast<uintptr_t>(d->output)|
        reinterpret_cast<uintptr_t>(d->workspace)|reinterpret_cast<uintptr_t>(d->qweight)) & 15u))
    return ONECAT_OK;
#if defined(LLR_QUOKKA_NT)
  constexpr bool nt=true;
#else
  constexpr bool nt=false;
#endif
  const size_t need=(size_t(n)*k+(nt?size_t(m)*k:0)+(sw?size_t(m)*n:0))*sizeof(half);
  if(d->workspace_bytes<need) return ONECAT_OK;
  auto lt=onecat::detail::unwrap_cublaslt(sess);
  QuokkaPlan plan;
  if(!plan.init(lt,n,k,m,nt))return ONECAT_OK;
  handled=true;
  auto* w=static_cast<half*>(d->workspace);
  auto* act=w+n*k;
  auto* out=sw?act+(nt?m*k:0):static_cast<half*>(d->output);
  const dim3 grid(n/32,k/64);
  const auto* sc=static_cast<const half*>(d->scales);
  const auto* zp=static_cast<const half*>(d->qzeros);
  if(g16) quokka_kn<8,16,true><<<grid,256,0,stream>>>(d->qweight,sc,zp,w,n,k);
  else if(g32w4) quokka_kn<4,32,true><<<grid,256,0,stream>>>(d->qweight,sc,zp,w,n,k);
  else quokka_kn<8,32,false><<<grid,256,0,stream>>>(d->qweight,sc,nullptr,w,n,k);
  auto rc=check_kernel_launch("quokka_kn");
  if(rc!=ONECAT_OK)return rc;
  if constexpr(nt) {
    quokka_mk_km<<<dim3(k/64,m/64),256,0,stream>>>(
        static_cast<const uint4*>(d->input),reinterpret_cast<uint4*>(act),m,k);
    rc=check_kernel_launch("quokka_mk_km");
    if(rc!=ONECAT_OK)return rc;
  }
  const float one=1,zero=0;
  auto cb=cublasLtMatmul(lt,plan.op,&one,w,plan.a,nt?act:d->input,plan.b,
                         &zero,out,plan.c,out,plan.c,&plan.algo,nullptr,0,stream);
  if(cb!=CUBLAS_STATUS_SUCCESS)return check_cublas(cb,"quokka_layout");
  if(sw) {
#if defined(LLR_QUOKKA_VEC)
    const int vectors=m*544;
    quokka_silu_vec8<<<(vectors+255)/256,256,0,stream>>>(
        reinterpret_cast<const uint4*>(out),static_cast<uint4*>(d->output),vectors);
#else
    wna16_silu_mul_slice_kernel<<<65535,256,0,stream>>>(
        out,nullptr,static_cast<half*>(d->output),m,n/2,0,n/2);
#endif
    return check_kernel_launch("quokka_layout_silu");
  }
  return ONECAT_OK;
}
