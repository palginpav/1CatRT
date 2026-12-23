// Порядок при merge_reg_unsorted: сначала две позиции первого ранга,
// затем две следующего и так далее. Ранги, исчерпавшие токены, пропускаются.
static __global__ void order_short_tp4(const int32_t* bt, const int32_t* pos,
                                       const int32_t* lens, int32_t* output,
                                       int capacity, int dummy) {
  __shared__ int prefix[128], owner[128], count[4];
  int lane = threadIdx.x & 31;
  int row = blockIdx.x;
  int n = max(0, min(2048, min(lens[0], pos[row] + 1)));
  int32_t* target = output + row * 2048;
  for (int j = threadIdx.x; j < 2048; j += blockDim.x) target[j] = -1;
  if (threadIdx.x < 32) {
    int ranks[4] = {};
#pragma unroll
    for (int base = 0; base < 128; base += 32) {
      int page = base + lane;
      int vb = page < capacity && page * 16 < n ? bt[page] : -1;
      int r = (vb < 0 || (dummy > 0 && vb == dummy)) ? -1 : vb & 3;
      owner[page] = r;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        unsigned mask = __ballot_sync(0xffffffff, r == t);
        if (r == t) prefix[page] = ranks[t] + 16 * __popc(mask & ((1u << lane) - 1));
        ranks[t] += 16 * __popc(mask);
        int tail = ((n - 1) >> 4) - base;
        if ((n & 15) && tail >= 0 && tail < 32 && (mask & (1u << tail)))
          ranks[t] -= 16 - (n & 15);
      }
    }
    if (lane < 4) count[lane] = ranks[lane];
  }
  __syncthreads();
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    int r = owner[j >> 4];
    if (r < 0) continue;
    int slot = prefix[j >> 4] + (j & 15);
    int order = slot & 1;
#pragma unroll
    for (int t = 0; t < 4; ++t) order += min(count[t], (slot & ~1) + (t < r ? 2 : 0));
    if (order < 2048) target[order] = j;
  }
}
