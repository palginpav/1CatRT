// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Quokka. После сложения с остатком, до входной нормировки следующего блока.
// Матрица [выход, вход], смещение и накопление FP32. Никаких аллокаций при захвате графа.
#include "../common/sm70_common.cuh"

namespace {
constexpr int H = 5120;

// Малые M. Одна строка матрицы на варп, смещение только после редукции.
__global__ void relay_decode(const half* __restrict__ x, const float* __restrict__ w,
                             const float* __restrict__ b, half* __restrict__ y) {
  const int lane = threadIdx.x % 32;
  const int j = blockIdx.x * 8 + threadIdx.x / 32;
  const int base = static_cast<int>(blockIdx.y) * H;
  float sum = 0.f;
#pragma unroll 4
  for (int k = lane; k < H; k += 32) {
    sum = fmaf(__half2float(x[base + k]), w[j * H + k], sum);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
  if (!lane) y[base + j] = __float2half_rn(sum + b[j]);
}

// Блок 16 строк входа на 64 выхода. Не читаем элементы за последним токеном.
__global__ void relay_prefill(const half* __restrict__ x, const float* __restrict__ w,
                              const float* __restrict__ b, half* __restrict__ y, int rows) {
  __shared__ float xs[16][17];
  __shared__ float ws[64][17];
  const int tx = threadIdx.x % 16;
  const int ty = threadIdx.x / 16;
  const int j = blockIdx.x * 64;
  const int row = blockIdx.y * 16 + ty;
  float sum[4] = {};
  for (int base = 0; base < H; base += 16) {
    xs[ty][tx] = row < rows ? __half2float(x[row * H + base + tx]) : 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      ws[t * 16 + ty][tx] = w[(j + t * 16 + ty) * H + base + tx];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int t = 0; t < 4; ++t) sum[t] = fmaf(xs[ty][k], ws[t * 16 + tx][k], sum[t]);
    }
    __syncthreads();
  }
  if (row < rows) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int col = j + t * 16 + tx;
      y[row * H + col] = __float2half_rn(sum[t] + b[col]);
    }
  }
}
}  // namespace

extern "C" OnecatStatus onecat_quokka_relay_fp16(void* residual, void* hidden,
                                                  const void* weight, const void* bias,
                                                  int rows, int width, OnecatStream stream) {
  if (!residual || !hidden || residual == hidden || !weight || !bias ||
      rows <= 0 || rows > 419430 || width != H) {
    onecat::detail::set_last_error("onecat_quokka_relay_fp16: invalid dimensions or buffers");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, "quokka device");
  const auto cu = onecat::detail::unwrap_stream(stream);
  const auto* x = static_cast<const half*>(residual);
  const auto* w = static_cast<const float*>(weight);
  const auto* b = static_cast<const float*>(bias);
  auto* y = static_cast<half*>(hidden);
  if (rows < 8) {
    relay_decode<<<dim3(H / 8, rows), 256, 0, cu>>>(x, w, b, y);
  } else {
    relay_prefill<<<dim3(H / 64, (rows + 15) / 16), 256, 0, cu>>>(x, w, b, y, rows);
  }
  const auto rc = onecat::sm70::check_kernel_launch("quokka_relay");
  if (rc != ONECAT_OK) return rc;
  return onecat::detail::check_cuda(
      cudaMemcpyAsync(residual, hidden, static_cast<size_t>(rows) * H * sizeof(half),
                      cudaMemcpyDeviceToDevice, cu), "quokka residual");
}
