// Shared low-level HIP ops for Breeze-TTS-2 on AMD Strix Halo (gfx1151, wave32).
// - W8A16 per-row symmetric INT8 GEMV (B=1 and CFG-fused B=2)
// - U4A16 asymmetric group_size=32 UINT4 GEMV (B=1 and CFG-fused B=2)
// - RMSNorm (uncentered and centered 1+w), QK-RMSNorm, SwiGLU, GeLU-tanh
// - RoPE (standard, Llama-3 scaled, linear scaled)
// - Split-K GQA decode attention (causal + sliding-window)
// - GPU CFG combine + repetition penalty + top-k/top-p sampling

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace halo_breeze_ops {
namespace {

constexpr int kWave = 32;

__device__ __forceinline__ float wave_sum(float x) {
    for (int d = kWave / 2; d; d >>= 1) x += __shfl_xor(x, d, kWave);
    return x;
}

__device__ __forceinline__ float bf16f(const hip_bfloat16 x) {
    return static_cast<float>(x);
}

// Fast 4-row-per-block W8A16 GEMV (B=1): reads x via L1/L2 (zero LDS, max occupancy!).
__global__ __launch_bounds__(128) void w8a16_gemv_b1_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
        }
    }
    acc = wave_sum(acc) * scale[row];
    if (lane == 0) y[row] = hip_bfloat16(acc);
}

// 1 block (128 threads = 4 warps) computes 1 row by splitting cols across 4 warps!
// Ideal when rows is small (<= 2048) and cols is large (e.g. [1024, 8192], [1024, 1024], [1536, 1024]):
// launches `rows` blocks (1024+ blocks across 40 CUs) and reads x directly through L1/L2 (zero LDS barrier!).
__global__ __launch_bounds__(128) void w8a16_gemv_b1_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    for (int chunk = tid; chunk < vec16_cols; chunk += 128) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
        }
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        y[row] = hip_bfloat16((wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale[row]);
    }
}

__global__ __launch_bounds__(128) void w8a16_gemv_b2_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc0 = 0.0f, acc1 = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    const int vec16_cols = cols >> 4;
    for (int chunk = tid; chunk < vec16_cols; chunk += 128) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 a0 = x0_vec[chunk * 2], a1 = x0_vec[chunk * 2 + 1];
        const uint4 b0 = x1_vec[chunk * 2], b1 = x1_vec[chunk * 2 + 1];
        const hip_bfloat16* xa0 = reinterpret_cast<const hip_bfloat16*>(&a0);
        const hip_bfloat16* xa1 = reinterpret_cast<const hip_bfloat16*>(&a1);
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&b0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&b1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q0 = static_cast<float>(q[i]);
            const float q1 = static_cast<float>(q[i + 8]);
            acc0 = fmaf(q0, bf16f(xa0[i]), acc0);
            acc0 = fmaf(q1, bf16f(xa1[i]), acc0);
            acc1 = fmaf(q0, bf16f(xb0[i]), acc1);
            acc1 = fmaf(q1, bf16f(xb1[i]), acc1);
        }
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    __shared__ float wsum0[4], wsum1[4];
    if (lane == 0) { wsum0[warp] = acc0; wsum1[warp] = acc1; }
    __syncthreads();
    if (tid == 0) {
        const float sc = scale[row];
        y[row] = hip_bfloat16((wsum0[0] + wsum0[1] + wsum0[2] + wsum0[3]) * sc);
        y[rows + row] = hip_bfloat16((wsum1[0] + wsum1[1] + wsum1[2] + wsum1[3]) * sc);
    }
}

// ── W8A16 GEMV (B=2 CFG-fused, zero-LDS high occupancy) ───────────────────
__global__ __launch_bounds__(128) void w8a16_gemv_b2_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    const int vec16_cols = cols >> 4;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 a0 = x0_vec[chunk * 2];
        const uint4 a1 = x0_vec[chunk * 2 + 1];
        const uint4 b0 = x1_vec[chunk * 2];
        const uint4 b1 = x1_vec[chunk * 2 + 1];
        const hip_bfloat16* xa0 = reinterpret_cast<const hip_bfloat16*>(&a0);
        const hip_bfloat16* xa1 = reinterpret_cast<const hip_bfloat16*>(&a1);
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&b0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&b1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q0 = static_cast<float>(q[i]);
            const float q1 = static_cast<float>(q[i + 8]);
            acc0 = fmaf(q0, bf16f(xa0[i]), acc0);
            acc0 = fmaf(q1, bf16f(xa1[i]), acc0);
            acc1 = fmaf(q0, bf16f(xb0[i]), acc1);
            acc1 = fmaf(q1, bf16f(xb1[i]), acc1);
        }
    }
    const float sc = scale[row];
    acc0 = wave_sum(acc0) * sc;
    acc1 = wave_sum(acc1) * sc;
    if (lane == 0) {
        y[row] = hip_bfloat16(acc0);
        y[rows + row] = hip_bfloat16(acc1);
    }
}

// ── U4A16 g=32 GEMV (B=1, zero-LDS high occupancy) ─────────────────────────
__global__ __launch_bounds__(128) void u4a16_g32_gemv_b1_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float g_dot = 0.0f;
        float x_sum = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv = x_vec[g * 4 + widx];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float q0 = static_cast<float>(byte & 0xFu);
                const float q1 = static_cast<float>(byte >> 4);
                const float x0 = bf16f(xp[2 * j]);
                const float x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(q0, x0, g_dot);
                g_dot = fmaf(q1, x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = hip_bfloat16(acc);
}

// ── U4A16 g=32 GEMV (B=2 CFG-fused, zero-LDS high occupancy) ───────────────
__global__ __launch_bounds__(128) void u4a16_g32_gemv_b2_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float g_dot0 = 0.0f, x_sum0 = 0.0f;
        float g_dot1 = 0.0f, x_sum1 = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv0 = x0_vec[g * 4 + widx];
            const uint4 xv1 = x1_vec[g * 4 + widx];
            const hip_bfloat16* xp0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
            const hip_bfloat16* xp1 = reinterpret_cast<const hip_bfloat16*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float q0 = static_cast<float>(byte & 0xFu);
                const float q1 = static_cast<float>(byte >> 4);
                const float a0 = bf16f(xp0[2 * j]);
                const float a1 = bf16f(xp0[2 * j + 1]);
                const float b0 = bf16f(xp1[2 * j]);
                const float b1 = bf16f(xp1[2 * j + 1]);
                g_dot0 = fmaf(q0, a0, g_dot0);
                g_dot0 = fmaf(q1, a1, g_dot0);
                x_sum0 += a0 + a1;
                g_dot1 = fmaf(q0, b0, g_dot1);
                g_dot1 = fmaf(q1, b1, g_dot1);
                x_sum1 += b0 + b1;
            }
        }
        acc0 = fmaf(g_dot0, sc, fmaf(x_sum0, mn, acc0));
        acc1 = fmaf(g_dot1, sc, fmaf(x_sum1, mn, acc1));
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    if (lane == 0) {
        y[row] = hip_bfloat16(acc0);
        y[rows + row] = hip_bfloat16(acc1);
    }
}

// ── Fused W8A16 GEMV + Residual Add (y[r] += W[r,:] @ x) ───────────────────
// Eliminates separate launch_add_residual after o_proj and down_proj!
__global__ __launch_bounds__(128) void w8a16_gemv_add_b1_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    for (int chunk = tid; chunk < vec16_cols; chunk += 128) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
        }
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        y[row] = hip_bfloat16(bf16f(y[row]) + (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale[row]);
    }
}

__global__ __launch_bounds__(128) void w8a16_gemv_add_b2_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc0 = 0.0f, acc1 = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    const int vec16_cols = cols >> 4;
    for (int chunk = tid; chunk < vec16_cols; chunk += 128) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 a0 = x0_vec[chunk * 2], a1 = x0_vec[chunk * 2 + 1];
        const uint4 b0 = x1_vec[chunk * 2], b1 = x1_vec[chunk * 2 + 1];
        const hip_bfloat16* xa0 = reinterpret_cast<const hip_bfloat16*>(&a0);
        const hip_bfloat16* xa1 = reinterpret_cast<const hip_bfloat16*>(&a1);
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&b0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&b1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q0 = static_cast<float>(q[i]);
            const float q1 = static_cast<float>(q[i + 8]);
            acc0 = fmaf(q0, bf16f(xa0[i]), acc0);
            acc0 = fmaf(q1, bf16f(xa1[i]), acc0);
            acc1 = fmaf(q0, bf16f(xb0[i]), acc1);
            acc1 = fmaf(q1, bf16f(xb1[i]), acc1);
        }
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    __shared__ float wsum0[4], wsum1[4];
    if (lane == 0) { wsum0[warp] = acc0; wsum1[warp] = acc1; }
    __syncthreads();
    if (tid == 0) {
        const float sc = scale[row];
        y[row] = hip_bfloat16(bf16f(y[row]) + (wsum0[0] + wsum0[1] + wsum0[2] + wsum0[3]) * sc);
        y[rows + row] = hip_bfloat16(bf16f(y[rows + row]) + (wsum1[0] + wsum1[1] + wsum1[2] + wsum1[3]) * sc);
    }
}

// ── Fused W8A16 Gate+Up GEMV + SwiGLU ──────────────────────────────────────
// Directly computes y[r] = silu(W_gate[r,:] @ x) * (W_up[r,:] @ x) for r in [0..ffn)!
// Eliminates the 16384-element gate_up intermediate buffer write+read AND the SwiGLU kernel launch!
// 4 warps/block = 4 output rows per block.
__global__ __launch_bounds__(128) void w8a16_gate_up_swiglu_b1_kernel(
    const int8_t* __restrict__ w_gu, const float* __restrict__ scale_gu,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ffn) return;

    const auto* w_g = reinterpret_cast<const int4*>(w_gu + static_cast<size_t>(row) * cols);
    const auto* w_u = reinterpret_cast<const int4*>(w_gu + static_cast<size_t>(ffn + row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 pg = w_g[chunk];
        const int4 pu = w_u[chunk];
        const int8_t* qg = reinterpret_cast<const int8_t*>(&pg);
        const int8_t* qu = reinterpret_cast<const int8_t*>(&pu);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a0 = bf16f(xv0[i]);
            const float a1 = bf16f(xv1[i]);
            acc_g = fmaf(static_cast<float>(qg[i]), a0, acc_g);
            acc_g = fmaf(static_cast<float>(qg[i + 8]), a1, acc_g);
            acc_u = fmaf(static_cast<float>(qu[i]), a0, acc_u);
            acc_u = fmaf(static_cast<float>(qu[i + 8]), a1, acc_u);
        }
    }
    const float g = wave_sum(acc_g) * scale_gu[row];
    const float u = wave_sum(acc_u) * scale_gu[ffn + row];
    if (lane == 0) {
        y[row] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

__global__ __launch_bounds__(128) void w8a16_gate_up_swiglu_b2_kernel(
    const int8_t* __restrict__ w_gu, const float* __restrict__ scale_gu,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ffn) return;

    const auto* w_g = reinterpret_cast<const int4*>(w_gu + static_cast<size_t>(row) * cols);
    const auto* w_u = reinterpret_cast<const int4*>(w_gu + static_cast<size_t>(ffn + row) * cols);
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    const int vec16_cols = cols >> 4;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 pg = w_g[chunk];
        const int4 pu = w_u[chunk];
        const int8_t* qg = reinterpret_cast<const int8_t*>(&pg);
        const int8_t* qu = reinterpret_cast<const int8_t*>(&pu);
        const uint4 a0 = x0_vec[chunk * 2], a1 = x0_vec[chunk * 2 + 1];
        const uint4 b0 = x1_vec[chunk * 2], b1 = x1_vec[chunk * 2 + 1];
        const hip_bfloat16* xa0 = reinterpret_cast<const hip_bfloat16*>(&a0);
        const hip_bfloat16* xa1 = reinterpret_cast<const hip_bfloat16*>(&a1);
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&b0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&b1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float fqg0 = static_cast<float>(qg[i]), fqg1 = static_cast<float>(qg[i + 8]);
            const float fqu0 = static_cast<float>(qu[i]), fqu1 = static_cast<float>(qu[i + 8]);
            const float va0 = bf16f(xa0[i]), va1 = bf16f(xa1[i]);
            const float vb0 = bf16f(xb0[i]), vb1 = bf16f(xb1[i]);
            g0 = fmaf(fqg0, va0, g0); g0 = fmaf(fqg1, va1, g0);
            u0 = fmaf(fqu0, va0, u0); u0 = fmaf(fqu1, va1, u0);
            g1 = fmaf(fqg0, vb0, g1); g1 = fmaf(fqg1, vb1, g1);
            u1 = fmaf(fqu0, vb0, u1); u1 = fmaf(fqu1, vb1, u1);
        }
    }
    const float sc_g = scale_gu[row], sc_u = scale_gu[ffn + row];
    g0 = wave_sum(g0) * sc_g; u0 = wave_sum(u0) * sc_u;
    g1 = wave_sum(g1) * sc_g; u1 = wave_sum(u1) * sc_u;
    if (lane == 0) {
        y[row] = hip_bfloat16((g0 / (1.0f + expf(-g0))) * u0);
        y[ffn + row] = hip_bfloat16((g1 / (1.0f + expf(-g1))) * u1);
    }
}

// ── Fused U4A16 g=32 GEMV + Residual Add (for Backbone o_proj & down_proj) ──
__global__ __launch_bounds__(128) void u4a16_g32_gemv_add_b1_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float g_dot = 0.0f, x_sum = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv = x_vec[g * 4 + widx];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float x0 = bf16f(xp[2 * j]), x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(static_cast<float>(byte & 0xFu), x0, g_dot);
                g_dot = fmaf(static_cast<float>(byte >> 4), x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = hip_bfloat16(bf16f(y[row]) + acc);
}

__global__ __launch_bounds__(128) void u4a16_g32_gemv_add_b2_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float gd0 = 0.0f, xs0 = 0.0f, gd1 = 0.0f, xs1 = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv0 = x0_vec[g * 4 + widx], xv1 = x1_vec[g * 4 + widx];
            const hip_bfloat16* xp0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
            const hip_bfloat16* xp1 = reinterpret_cast<const hip_bfloat16*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float q0 = static_cast<float>(byte & 0xFu), q1 = static_cast<float>(byte >> 4);
                const float a0 = bf16f(xp0[2 * j]), a1 = bf16f(xp0[2 * j + 1]);
                const float b0 = bf16f(xp1[2 * j]), b1 = bf16f(xp1[2 * j + 1]);
                gd0 = fmaf(q0, a0, gd0); gd0 = fmaf(q1, a1, gd0); xs0 += a0 + a1;
                gd1 = fmaf(q0, b0, gd1); gd1 = fmaf(q1, b1, gd1); xs1 += b0 + b1;
            }
        }
        acc0 = fmaf(gd0, sc, fmaf(xs0, mn, acc0));
        acc1 = fmaf(gd1, sc, fmaf(xs1, mn, acc1));
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    if (lane == 0) {
        y[row] = hip_bfloat16(bf16f(y[row]) + acc0);
        y[rows + row] = hip_bfloat16(bf16f(y[rows + row]) + acc1);
    }
}

// 1-row-per-block U4A16 g=32 GEMV + Residual Add (4 warps split cols, for small rows like down_proj [1024, 8192]!)
__global__ __launch_bounds__(128) void u4a16_g32_gemv_add_b1_1row_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int g = tid; g < n_groups; g += 128) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float g_dot = 0.0f, x_sum = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv = x_vec[g * 4 + widx];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float x0 = bf16f(xp[2 * j]), x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(static_cast<float>(byte & 0xFu), x0, g_dot);
                g_dot = fmaf(static_cast<float>(byte >> 4), x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) y[row] = hip_bfloat16(bf16f(y[row]) + wsum[0] + wsum[1] + wsum[2] + wsum[3]);
}

__global__ __launch_bounds__(128) void u4a16_g32_gemv_add_b2_1row_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = tid; g < n_groups; g += 128) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float gd0 = 0.0f, xs0 = 0.0f, gd1 = 0.0f, xs1 = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv0 = x0_vec[g * 4 + widx], xv1 = x1_vec[g * 4 + widx];
            const hip_bfloat16* xp0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
            const hip_bfloat16* xp1 = reinterpret_cast<const hip_bfloat16*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float q0 = static_cast<float>(byte & 0xFu), q1 = static_cast<float>(byte >> 4);
                const float a0 = bf16f(xp0[2 * j]), a1 = bf16f(xp0[2 * j + 1]);
                const float b0 = bf16f(xp1[2 * j]), b1 = bf16f(xp1[2 * j + 1]);
                gd0 = fmaf(q0, a0, gd0); gd0 = fmaf(q1, a1, gd0); xs0 += a0 + a1;
                gd1 = fmaf(q0, b0, gd1); gd1 = fmaf(q1, b1, gd1); xs1 += b0 + b1;
            }
        }
        acc0 = fmaf(gd0, sc, fmaf(xs0, mn, acc0));
        acc1 = fmaf(gd1, sc, fmaf(xs1, mn, acc1));
    }
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    __shared__ float ws0[4], ws1[4];
    if (lane == 0) { ws0[warp] = acc0; ws1[warp] = acc1; }
    __syncthreads();
    if (tid == 0) {
        y[row] = hip_bfloat16(bf16f(y[row]) + ws0[0] + ws0[1] + ws0[2] + ws0[3]);
        y[rows + row] = hip_bfloat16(bf16f(y[rows + row]) + ws1[0] + ws1[1] + ws1[2] + ws1[3]);
    }
}

// Fast 2-row-per-warp U4A16 g=32 Gate+Up GEMV + SwiGLU (B=1):
// Reads input x[cols] once into LDS (cols=1024 -> 2 KiB LDS!) and computes gate+up for 4 rows/block.
// 4 warps/block = 4 rows/block, vectorized uint4 loads, zero redundant DRAM x-reads.
__global__ __launch_bounds__(128) void u4a16_g32_gate_up_swiglu_b1_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    __shared__ uint4 s_x[2048 / 8];  // 4 KiB LDS (covers cols=1024 and cols=2048!)
    const int vec8 = cols >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = threadIdx.x; c < vec8; c += 128) s_x[c] = x_vec[c];
    __syncthreads();

    if (row >= ffn) return;
    const int n_groups = cols >> 5;
    const uint4* wg = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const uint4* wu = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(ffn + row) * (cols >> 1));
    const __half* scg = scales + static_cast<size_t>(row) * n_groups;
    const __half* mng = mins + static_cast<size_t>(row) * n_groups;
    const __half* scu = scales + static_cast<size_t>(ffn + row) * n_groups;
    const __half* mnu = mins + static_cast<size_t>(ffn + row) * n_groups;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const uint4 pg = wg[g], pu = wu[g];
        const uint32_t wdg[4] = {pg.x, pg.y, pg.z, pg.w};
        const uint32_t wdu[4] = {pu.x, pu.y, pu.z, pu.w};
        float gdg = 0.0f, gdu = 0.0f, xs = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t bg = wdg[widx], bu = wdu[widx];
            const uint4 xv = s_x[g * 4 + widx];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t cg = (bg >> (j * 8)) & 0xFFu;
                const uint32_t cu = (bu >> (j * 8)) & 0xFFu;
                const float x0 = bf16f(xp[2 * j]), x1 = bf16f(xp[2 * j + 1]);
                gdg = fmaf(static_cast<float>(cg & 0xFu), x0, gdg);
                gdg = fmaf(static_cast<float>(cg >> 4), x1, gdg);
                gdu = fmaf(static_cast<float>(cu & 0xFu), x0, gdu);
                gdu = fmaf(static_cast<float>(cu >> 4), x1, gdu);
                xs += x0 + x1;
            }
        }
        acc_g = fmaf(gdg, __half2float(scg[g]), fmaf(xs, __half2float(mng[g]), acc_g));
        acc_u = fmaf(gdu, __half2float(scu[g]), fmaf(xs, __half2float(mnu[g]), acc_u));
    }
    const float gv = wave_sum(acc_g);
    const float uv = wave_sum(acc_u);
    if (lane == 0) y[row] = hip_bfloat16((gv / (1.0f + expf(-gv))) * uv);
}

__global__ __launch_bounds__(128) void u4a16_g32_gate_up_swiglu_b2_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ffn) return;
    const int n_groups = cols >> 5;
    const uint4* wg = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const uint4* wu = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(ffn + row) * (cols >> 1));
    const __half* scg = scales + static_cast<size_t>(row) * n_groups;
    const __half* mng = mins + static_cast<size_t>(row) * n_groups;
    const __half* scu = scales + static_cast<size_t>(ffn + row) * n_groups;
    const __half* mnu = mins + static_cast<size_t>(ffn + row) * n_groups;
    const auto* x0_vec = reinterpret_cast<const uint4*>(x);
    const auto* x1_vec = reinterpret_cast<const uint4*>(x + cols);
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const uint4 pg = wg[g], pu = wu[g];
        const uint32_t wdg[4] = {pg.x, pg.y, pg.z, pg.w};
        const uint32_t wdu[4] = {pu.x, pu.y, pu.z, pu.w};
        float gdg0 = 0.0f, gdu0 = 0.0f, xs0 = 0.0f;
        float gdg1 = 0.0f, gdu1 = 0.0f, xs1 = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t bg = wdg[widx], bu = wdu[widx];
            const uint4 xv0 = x0_vec[g * 4 + widx], xv1 = x1_vec[g * 4 + widx];
            const hip_bfloat16* xp0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
            const hip_bfloat16* xp1 = reinterpret_cast<const hip_bfloat16*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t cg = (bg >> (j * 8)) & 0xFFu;
                const uint32_t cu = (bu >> (j * 8)) & 0xFFu;
                const float qg0 = static_cast<float>(cg & 0xFu), qg1 = static_cast<float>(cg >> 4);
                const float qu0 = static_cast<float>(cu & 0xFu), qu1 = static_cast<float>(cu >> 4);
                const float a0 = bf16f(xp0[2 * j]), a1 = bf16f(xp0[2 * j + 1]);
                const float b0 = bf16f(xp1[2 * j]), b1 = bf16f(xp1[2 * j + 1]);
                gdg0 = fmaf(qg0, a0, gdg0); gdg0 = fmaf(qg1, a1, gdg0);
                gdu0 = fmaf(qu0, a0, gdu0); gdu0 = fmaf(qu1, a1, gdu0); xs0 += a0 + a1;
                gdg1 = fmaf(qg0, b0, gdg1); gdg1 = fmaf(qg1, b1, gdg1);
                gdu1 = fmaf(qu0, b0, gdu1); gdu1 = fmaf(qu1, b1, gdu1); xs1 += b0 + b1;
            }
        }
        const float sg = __half2float(scg[g]), mg = __half2float(mng[g]);
        const float su = __half2float(scu[g]), mu = __half2float(mnu[g]);
        ag0 = fmaf(gdg0, sg, fmaf(xs0, mg, ag0)); au0 = fmaf(gdu0, su, fmaf(xs0, mu, au0));
        ag1 = fmaf(gdg1, sg, fmaf(xs1, mg, ag1)); au1 = fmaf(gdu1, su, fmaf(xs1, mu, au1));
    }
    ag0 = wave_sum(ag0); au0 = wave_sum(au0);
    ag1 = wave_sum(ag1); au1 = wave_sum(au1);
    if (lane == 0) {
        y[row] = hip_bfloat16((ag0 / (1.0f + expf(-ag0))) * au0);
        y[ffn + row] = hip_bfloat16((ag1 / (1.0f + expf(-ag1))) * au1);
    }
}

// Fast W8A16 GEMV using hardware int8 dot4 (v_dot4_i32_i8 / __builtin_amdgcn_sdot4)!
// Pre-quantize input vector x[cols] into int8 + fp32 scale once per GEMV (or in RMSNorm!),
// OR even simpler: fuse RMSNorm -> int8 activation quantization, and run hardware sdot4 GEMV!
//
// Here we first add a 4-element-per-lane int8 -> f32 + 2-row-per-warp / 4-warp-per-block kernel
// AND a fused RMSNorm + Q8_1 quantizer + hardware sdot4 W8A8 GEMV!

// Quantize BF16 x[batch, cols] -> int8 x_q[batch, cols] + float x_scale[batch]
__global__ void quantize_bf16_to_i8_kernel(
    const hip_bfloat16* __restrict__ x,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_scale,
    int cols) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const hip_bfloat16* xb = x + static_cast<size_t>(b) * cols;
    __shared__ float smax[256];
    float local_max = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        local_max = fmaxf(local_max, fabsf(bf16f(xb[c])));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int st = 128; st; st >>= 1) {
        if (tid < st) smax[tid] = fmaxf(smax[tid], smax[tid + st]);
        __syncthreads();
    }
    const float sc = fmaxf(smax[0], 1e-8f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    if (tid == 0) x_scale[b] = sc;
    int8_t* qb = x_q + static_cast<size_t>(b) * cols;
    for (int c = tid; c < cols; c += 256) {
        int q = __float2int_rn(bf16f(xb[c]) * inv_sc);
        qb[c] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

// Fused RMSNorm(x, weight, eps) -> int8 x_q[batch, cols] + float x_scale[batch]
__global__ void rmsnorm_to_i8_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    int8_t* __restrict__ x_q,
    float* __restrict__ x_scale,
    int cols, float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const hip_bfloat16* xb = x + static_cast<size_t>(b) * cols;
    __shared__ float s_red[256];
    __shared__ float s_norm[8192];  // fits up to cols=8192 (32 KiB)
    float sum = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = bf16f(xb[c]);
        sum = fmaf(v, v, sum);
    }
    s_red[tid] = sum;
    __syncthreads();
    for (int st = 128; st; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(cols) + eps);
    float local_max = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float nv = bf16f(xb[c]) * inv_rms * bf16f(weight[c]);
        s_norm[c] = nv;
        local_max = fmaxf(local_max, fabsf(nv));
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (int st = 128; st; st >>= 1) {
        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
        __syncthreads();
    }
    const float sc = fmaxf(s_red[0], 1e-8f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    if (tid == 0) x_scale[b] = sc;
    int8_t* qb = x_q + static_cast<size_t>(b) * cols;
    for (int c = tid; c < cols; c += 256) {
        int q = __float2int_rn(s_norm[c] * inv_sc);
        qb[c] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

// Hardware RDNA3.5 v_dot4_i32_i8 (__builtin_amdgcn_sudot4) W8A8 GEMV!
// 1 uint4 load = 16 int8 = 4 hardware sudot4 instructions (8x fewer ALU ops than scalar fmaf!).
__device__ __forceinline__ int32_t sdot4_u32(uint32_t a, uint32_t b, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), acc, false);
}

// 4 warps/block = 4 rows/block (for large rows like 8192)
__global__ __launch_bounds__(128) void w8a8_sdot4_gemv_b1_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ w_scale,
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    hip_bfloat16* __restrict__ y, int rows, int cols, bool add_res) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const auto* wv = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* xv = reinterpret_cast<const uint4*>(x_q);
    const int n16 = cols >> 4;
    int32_t acc = 0;
    for (int c = lane; c < n16; c += 32) {
        const uint4 ww = wv[c];
        const uint4 xx = xv[c];
        acc = sdot4_u32(ww.x, xx.x, acc);
        acc = sdot4_u32(ww.y, xx.y, acc);
        acc = sdot4_u32(ww.z, xx.z, acc);
        acc = sdot4_u32(ww.w, xx.w, acc);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (lane == 0) {
        const float val = static_cast<float>(acc) * (w_scale[row] * x_scale[0]);
        y[row] = add_res ? hip_bfloat16(bf16f(y[row]) + val) : hip_bfloat16(val);
    }
}

// 1 row/block (4 warps split cols, for small rows like 1024/1536)
__global__ __launch_bounds__(128) void w8a8_sdot4_gemv_b1_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ w_scale,
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    hip_bfloat16* __restrict__ y, int rows, int cols, bool add_res) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const auto* wv = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* xv = reinterpret_cast<const uint4*>(x_q);
    const int n16 = cols >> 4;
    int32_t acc = 0;
    for (int c = tid; c < n16; c += 128) {
        const uint4 ww = wv[c];
        const uint4 xx = xv[c];
        acc = sdot4_u32(ww.x, xx.x, acc);
        acc = sdot4_u32(ww.y, xx.y, acc);
        acc = sdot4_u32(ww.z, xx.z, acc);
        acc = sdot4_u32(ww.w, xx.w, acc);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    __shared__ int32_t wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const int32_t tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float val = static_cast<float>(tot) * (w_scale[row] * x_scale[0]);
        y[row] = add_res ? hip_bfloat16(bf16f(y[row]) + val) : hip_bfloat16(val);
    }
}

// Hardware sdot4 W8A8 GEMV (B=2 CFG-fused, 1 row/block)
__global__ __launch_bounds__(128) void w8a8_sdot4_gemv_b2_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ w_scale,
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    hip_bfloat16* __restrict__ y, int rows, int cols, bool add_res) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const auto* wv = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* x0v = reinterpret_cast<const uint4*>(x_q);
    const auto* x1v = reinterpret_cast<const uint4*>(x_q + cols);
    const int n16 = cols >> 4;
    int32_t a0 = 0, a1 = 0;
    for (int c = tid; c < n16; c += 128) {
        const uint4 ww = wv[c];
        const uint4 xx0 = x0v[c], xx1 = x1v[c];
        a0 = sdot4_u32(ww.x, xx0.x, a0); a1 = sdot4_u32(ww.x, xx1.x, a1);
        a0 = sdot4_u32(ww.y, xx0.y, a0); a1 = sdot4_u32(ww.y, xx1.y, a1);
        a0 = sdot4_u32(ww.z, xx0.z, a0); a1 = sdot4_u32(ww.z, xx1.z, a1);
        a0 = sdot4_u32(ww.w, xx0.w, a0); a1 = sdot4_u32(ww.w, xx1.w, a1);
    }
    for (int d = 16; d; d >>= 1) {
        a0 += __shfl_xor(a0, d, 32);
        a1 += __shfl_xor(a1, d, 32);
    }
    __shared__ int32_t ws0[4], ws1[4];
    if (lane == 0) { ws0[warp] = a0; ws1[warp] = a1; }
    __syncthreads();
    if (tid == 0) {
        const float wsc = w_scale[row];
        const float v0 = static_cast<float>(ws0[0] + ws0[1] + ws0[2] + ws0[3]) * (wsc * x_scale[0]);
        const float v1 = static_cast<float>(ws1[0] + ws1[1] + ws1[2] + ws1[3]) * (wsc * x_scale[1]);
        y[row] = add_res ? hip_bfloat16(bf16f(y[row]) + v0) : hip_bfloat16(v0);
        y[rows + row] = add_res ? hip_bfloat16(bf16f(y[rows + row]) + v1) : hip_bfloat16(v1);
    }
}

// Hardware sdot4 W8A8 Gate+Up GEMV + SwiGLU (B=1 and B=2)
__global__ __launch_bounds__(128) void w8a8_sdot4_gate_up_swiglu_b1_kernel(
    const int8_t* __restrict__ w_gu, const float* __restrict__ w_scale,
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    hip_bfloat16* __restrict__ y, int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ffn) return;
    const auto* wg = reinterpret_cast<const uint4*>(w_gu + static_cast<size_t>(row) * cols);
    const auto* wu = reinterpret_cast<const uint4*>(w_gu + static_cast<size_t>(ffn + row) * cols);
    const auto* xv = reinterpret_cast<const uint4*>(x_q);
    const int n16 = cols >> 4;
    int32_t ag = 0, au = 0;
    for (int c = lane; c < n16; c += 32) {
        const uint4 gg = wg[c], uu = wu[c], xx = xv[c];
        ag = sdot4_u32(gg.x, xx.x, ag); au = sdot4_u32(uu.x, xx.x, au);
        ag = sdot4_u32(gg.y, xx.y, ag); au = sdot4_u32(uu.y, xx.y, au);
        ag = sdot4_u32(gg.z, xx.z, ag); au = sdot4_u32(uu.z, xx.z, au);
        ag = sdot4_u32(gg.w, xx.w, ag); au = sdot4_u32(uu.w, xx.w, au);
    }
    for (int d = 16; d; d >>= 1) {
        ag += __shfl_xor(ag, d, 32);
        au += __shfl_xor(au, d, 32);
    }
    if (lane == 0) {
        const float xs = x_scale[0];
        const float g = static_cast<float>(ag) * (w_scale[row] * xs);
        const float u = static_cast<float>(au) * (w_scale[ffn + row] * xs);
        y[row] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

__global__ __launch_bounds__(128) void w8a8_sdot4_gate_up_swiglu_b2_kernel(
    const int8_t* __restrict__ w_gu, const float* __restrict__ w_scale,
    const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
    hip_bfloat16* __restrict__ y, int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= ffn) return;
    const auto* wg = reinterpret_cast<const uint4*>(w_gu + static_cast<size_t>(row) * cols);
    const auto* wu = reinterpret_cast<const uint4*>(w_gu + static_cast<size_t>(ffn + row) * cols);
    const auto* x0v = reinterpret_cast<const uint4*>(x_q);
    const auto* x1v = reinterpret_cast<const uint4*>(x_q + cols);
    const int n16 = cols >> 4;
    int32_t ag0 = 0, au0 = 0, ag1 = 0, au1 = 0;
    for (int c = lane; c < n16; c += 32) {
        const uint4 gg = wg[c], uu = wu[c];
        const uint4 x0 = x0v[c], x1 = x1v[c];
        ag0 = sdot4_u32(gg.x, x0.x, ag0); au0 = sdot4_u32(uu.x, x0.x, au0);
        ag1 = sdot4_u32(gg.x, x1.x, ag1); au1 = sdot4_u32(uu.x, x1.x, au1);
        ag0 = sdot4_u32(gg.y, x0.y, ag0); au0 = sdot4_u32(uu.y, x0.y, au0);
        ag1 = sdot4_u32(gg.y, x1.y, ag1); au1 = sdot4_u32(uu.y, x1.y, au1);
        ag0 = sdot4_u32(gg.z, x0.z, ag0); au0 = sdot4_u32(uu.z, x0.z, au0);
        ag1 = sdot4_u32(gg.z, x1.z, ag1); au1 = sdot4_u32(uu.z, x1.z, au1);
        ag0 = sdot4_u32(gg.w, x0.w, ag0); au0 = sdot4_u32(uu.w, x0.w, au0);
        ag1 = sdot4_u32(gg.w, x1.w, ag1); au1 = sdot4_u32(uu.w, x1.w, au1);
    }
    for (int d = 16; d; d >>= 1) {
        ag0 += __shfl_xor(ag0, d, 32); au0 += __shfl_xor(au0, d, 32);
        ag1 += __shfl_xor(ag1, d, 32); au1 += __shfl_xor(au1, d, 32);
    }
    if (lane == 0) {
        const float wsg = w_scale[row], wsu = w_scale[ffn + row];
        const float g0 = static_cast<float>(ag0) * (wsg * x_scale[0]);
        const float u0 = static_cast<float>(au0) * (wsu * x_scale[0]);
        const float g1 = static_cast<float>(ag1) * (wsg * x_scale[1]);
        const float u1 = static_cast<float>(au1) * (wsu * x_scale[1]);
        y[row] = hip_bfloat16((g0 / (1.0f + expf(-g0))) * u0);
        y[ffn + row] = hip_bfloat16((g1 / (1.0f + expf(-g1))) * u1);
    }
}

// ── Fused FP32 Head GEMV (high-occupancy, 1 row/block or 4 rows/block) ─────
// For codebooks_head [2051, 1024] and lm_head [2052, 2048]:
// 1 block (128 threads) computes 4 rows using uint4 (128-bit = 4 floats) vectorized loads!
__global__ __launch_bounds__(128) void f32_head_gemv_kernel(
    const float* __restrict__ w, const hip_bfloat16* __restrict__ x,
    float* __restrict__ logits, int rows, int cols, int batch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    const int b = blockIdx.y;
    if (b >= batch || row >= rows) return;

    const auto* wv = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * cols);
    const auto* xv = reinterpret_cast<const uint2*>(x + static_cast<size_t>(b) * cols);
    const int n4 = cols >> 2;
    float acc = 0.0f;
    for (int c = lane; c < n4; c += 32) {
        const float4 wf = wv[c];
        const uint2 xp = xv[c];
        const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
        acc = fmaf(wf.x, bf16f(xh[0]), acc);
        acc = fmaf(wf.y, bf16f(xh[1]), acc);
        acc = fmaf(wf.z, bf16f(xh[2]), acc);
        acc = fmaf(wf.w, bf16f(xh[3]), acc);
    }
    acc = wave_sum(acc);
    if (lane == 0) logits[static_cast<size_t>(b) * rows + row] = acc;
}

// ── Dequantizers (for prefill via hipBLASLt BF16 GEMM) ─────────────────────
__global__ void w8a16_dequant_kernel(const int8_t* __restrict__ w,
                                     const float* __restrict__ scale,
                                     hip_bfloat16* __restrict__ out,
                                     size_t count, int cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = static_cast<int>(i / static_cast<size_t>(cols));
    out[i] = hip_bfloat16(static_cast<float>(w[i]) * scale[row]);
}

__global__ void u4a16_g32_dequant_kernel(const uint8_t* __restrict__ qw,
                                         const __half* __restrict__ scales,
                                         const __half* __restrict__ mins,
                                         hip_bfloat16* __restrict__ out,
                                         int rows, int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const uint8_t byte = qw[static_cast<size_t>(r) * (cols >> 1) + (c >> 1)];
    const int q = (c & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
    const int g = c >> 5;
    const int ng = cols >> 5;
    const float sc = __half2float(scales[static_cast<size_t>(r) * ng + g]);
    const float mn = __half2float(mins[static_cast<size_t>(r) * ng + g]);
    out[idx] = hip_bfloat16(mn + sc * static_cast<float>(q));
}

// ── Elementwise Norms & Activations ────────────────────────────────────────
__global__ void rmsnorm_kernel(const hip_bfloat16* __restrict__ x,
                               const hip_bfloat16* __restrict__ weight,
                               hip_bfloat16* __restrict__ y,
                               int rows, int cols, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float partial[256];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = bf16f(x[static_cast<size_t>(row) * cols + c]);
        sum = fmaf(v, v, sum);
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const size_t idx = static_cast<size_t>(row) * cols + c;
        y[idx] = hip_bfloat16(bf16f(x[idx]) * inv * bf16f(weight[c]));
    }
}

__global__ void swiglu_kernel(const hip_bfloat16* __restrict__ gate_up,
                              hip_bfloat16* __restrict__ y,
                              int rows, int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * width) return;
    const int row = static_cast<int>(i / width);
    const int c = static_cast<int>(i % width);
    const float g = bf16f(gate_up[static_cast<size_t>(row) * width * 2 + c]);
    const float u = bf16f(gate_up[static_cast<size_t>(row) * width * 2 + width + c]);
    y[i] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void geglu_tanh_kernel(const hip_bfloat16* __restrict__ gate_up,
                                  hip_bfloat16* __restrict__ y,
                                  int rows, int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * width) return;
    const int row = static_cast<int>(i / width);
    const int c = static_cast<int>(i % width);
    const float g = bf16f(gate_up[static_cast<size_t>(row) * width * 2 + c]);
    const float u = bf16f(gate_up[static_cast<size_t>(row) * width * 2 + width + c]);
    // gelu_pytorch_tanh: 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
    const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    const float act = 0.5f * g * (1.0f + tanhf(inner));
    y[i] = hip_bfloat16(act * u);
}

__global__ void add_residual_kernel(hip_bfloat16* __restrict__ dst,
                                    const hip_bfloat16* __restrict__ src,
                                    size_t count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = hip_bfloat16(bf16f(dst[i]) + bf16f(src[i]));
}

}  // namespace

void launch_w8a16_gemv(const int8_t* w, const float* scale,
                       const hip_bfloat16* x, hip_bfloat16* y,
                       int rows, int cols, int batch, hipStream_t stream) {
    if (batch == 2) {
        if (rows <= 2048) {
            w8a16_gemv_b2_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
                w, scale, x, y, rows, cols);
        } else {
            w8a16_gemv_b2_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
                w, scale, x, y, rows, cols);
        }
    } else {
        for (int b = 0; b < batch; ++b) {
            if (rows <= 2048) {
                w8a16_gemv_b1_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
                    w, scale, x + static_cast<size_t>(b) * cols,
                    y + static_cast<size_t>(b) * rows, rows, cols);
            } else {
                w8a16_gemv_b1_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
                    w, scale, x + static_cast<size_t>(b) * cols,
                    y + static_cast<size_t>(b) * rows, rows, cols);
            }
        }
    }
}

void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, int batch, hipStream_t stream) {
    if (batch == 2) {
        u4a16_g32_gemv_b2_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
            qw, scales, mins, x, y, rows, cols);
    } else {
        for (int b = 0; b < batch; ++b) {
            u4a16_g32_gemv_b1_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
                qw, scales, mins, x + static_cast<size_t>(b) * cols,
                y + static_cast<size_t>(b) * rows, rows, cols);
        }
    }
}

void launch_w8a16_gemv_add(const int8_t* w, const float* scale,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, int batch, hipStream_t stream) {
    if (batch == 2) {
        w8a16_gemv_add_b2_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
            w, scale, x, y, rows, cols);
    } else {
        for (int b = 0; b < batch; ++b) {
            w8a16_gemv_add_b1_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
                w, scale, x + static_cast<size_t>(b) * cols,
                y + static_cast<size_t>(b) * rows, rows, cols);
        }
    }
}

void launch_w8a16_gate_up_swiglu(const int8_t* w_gu, const float* scale_gu,
                                 const hip_bfloat16* x, hip_bfloat16* y,
                                 int ffn, int cols, int batch, hipStream_t stream) {
    if (batch == 2) {
        w8a16_gate_up_swiglu_b2_kernel<<<dim3((ffn + 3) / 4), dim3(128), 0, stream>>>(
            w_gu, scale_gu, x, y, ffn, cols);
    } else {
        for (int b = 0; b < batch; ++b) {
            w8a16_gate_up_swiglu_b1_kernel<<<dim3((ffn + 3) / 4), dim3(128), 0, stream>>>(
                w_gu, scale_gu, x + static_cast<size_t>(b) * cols,
                y + static_cast<size_t>(b) * ffn, ffn, cols);
        }
    }
}

void launch_u4a16_g32_gemv_add(const uint8_t* qw, const __half* scales, const __half* mins,
                               const hip_bfloat16* x, hip_bfloat16* y,
                               int rows, int cols, int batch, hipStream_t stream) {
    if (batch == 2) {
        if (rows <= 2048 && cols >= 4096) {
            u4a16_g32_gemv_add_b2_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
                qw, scales, mins, x, y, rows, cols);
        } else {
            u4a16_g32_gemv_add_b2_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
                qw, scales, mins, x, y, rows, cols);
        }
    } else {
        for (int b = 0; b < batch; ++b) {
            if (rows <= 2048 && cols >= 4096) {
                u4a16_g32_gemv_add_b1_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
                    qw, scales, mins, x + static_cast<size_t>(b) * cols,
                    y + static_cast<size_t>(b) * rows, rows, cols);
            } else {
                u4a16_g32_gemv_add_b1_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
                    qw, scales, mins, x + static_cast<size_t>(b) * cols,
                    y + static_cast<size_t>(b) * rows, rows, cols);
            }
        }
    }
}

void launch_u4a16_g32_gate_up_swiglu(const uint8_t* qw, const __half* scales, const __half* mins,
                                     const hip_bfloat16* x, hip_bfloat16* y,
                                     int ffn, int cols, int batch, hipStream_t stream) {
    if (batch == 2) {
        u4a16_g32_gate_up_swiglu_b2_kernel<<<dim3((ffn + 3) / 4), dim3(128), 0, stream>>>(
            qw, scales, mins, x, y, ffn, cols);
    } else {
        for (int b = 0; b < batch; ++b) {
            u4a16_g32_gate_up_swiglu_b1_kernel<<<dim3((ffn + 3) / 4), dim3(128), 0, stream>>>(
                qw, scales, mins, x + static_cast<size_t>(b) * cols,
                y + static_cast<size_t>(b) * ffn, ffn, cols);
        }
    }
}

void launch_quantize_bf16_to_i8(const hip_bfloat16* x, int8_t* x_q, float* x_scale,
                                int batch, int cols, hipStream_t stream) {
    quantize_bf16_to_i8_kernel<<<dim3(batch), dim3(256), 0, stream>>>(x, x_q, x_scale, cols);
}

void launch_rmsnorm_to_i8(const hip_bfloat16* x, const hip_bfloat16* weight,
                          int8_t* x_q, float* x_scale,
                          int batch, int cols, float eps, hipStream_t stream) {
    rmsnorm_to_i8_kernel<<<dim3(batch), dim3(256), 0, stream>>>(x, weight, x_q, x_scale, cols, eps);
}

void launch_w8a8_sdot4_gemv(const int8_t* w, const float* w_scale,
                            const int8_t* x_q, const float* x_scale,
                            hip_bfloat16* y, int rows, int cols, int batch,
                            bool add_res, hipStream_t stream) {
    if (batch == 2) {
        w8a8_sdot4_gemv_b2_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
            w, w_scale, x_q, x_scale, y, rows, cols, add_res);
    } else {
        if (rows <= 2048) {
            w8a8_sdot4_gemv_b1_1row_kernel<<<dim3(rows), dim3(128), 0, stream>>>(
                w, w_scale, x_q, x_scale, y, rows, cols, add_res);
        } else {
            w8a8_sdot4_gemv_b1_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
                w, w_scale, x_q, x_scale, y, rows, cols, add_res);
        }
    }
}

void launch_w8a8_sdot4_gate_up_swiglu(const int8_t* w_gu, const float* w_scale,
                                      const int8_t* x_q, const float* x_scale,
                                      hip_bfloat16* y, int ffn, int cols, int batch,
                                      hipStream_t stream) {
    if (batch == 2) {
        w8a8_sdot4_gate_up_swiglu_b2_kernel<<<dim3((ffn + 3) / 4), dim3(128), 0, stream>>>(
            w_gu, w_scale, x_q, x_scale, y, ffn, cols);
    } else {
        w8a8_sdot4_gate_up_swiglu_b1_kernel<<<dim3((ffn + 3) / 4), dim3(128), 0, stream>>>(
            w_gu, w_scale, x_q, x_scale, y, ffn, cols);
    }
}

void launch_f32_head_gemv(const float* w, const hip_bfloat16* x,
                          float* logits, int rows, int cols, int batch,
                          hipStream_t stream) {
    f32_head_gemv_kernel<<<dim3((rows + 3) / 4, batch), dim3(128), 0, stream>>>(
        w, x, logits, rows, cols, batch);
}

void launch_w8a16_dequant(const int8_t* w, const float* scale, hip_bfloat16* out,
                          size_t count, int cols, hipStream_t stream) {
    w8a16_dequant_kernel<<<dim3(static_cast<unsigned int>((count + 255) / 256)),
                           dim3(256), 0, stream>>>(w, scale, out, count, cols);
}

void launch_u4a16_g32_dequant(const uint8_t* qw, const __half* scales, const __half* mins,
                              hip_bfloat16* out, int rows, int cols, hipStream_t stream) {
    const size_t total = static_cast<size_t>(rows) * cols;
    u4a16_g32_dequant_kernel<<<dim3(static_cast<unsigned int>((total + 255) / 256)),
                               dim3(256), 0, stream>>>(qw, scales, mins, out, rows, cols);
}

void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight,
                    hip_bfloat16* y, int rows, int cols, float eps, hipStream_t stream) {
    rmsnorm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(x, weight, y, rows, cols, eps);
}

void launch_swiglu(const hip_bfloat16* gate_up, hip_bfloat16* y,
                   int rows, int width, hipStream_t stream) {
    const size_t total = static_cast<size_t>(rows) * width;
    swiglu_kernel<<<dim3(static_cast<unsigned int>((total + 255) / 256)),
                    dim3(256), 0, stream>>>(gate_up, y, rows, width);
}

void launch_geglu_tanh(const hip_bfloat16* gate_up, hip_bfloat16* y,
                       int rows, int width, hipStream_t stream) {
    const size_t total = static_cast<size_t>(rows) * width;
    geglu_tanh_kernel<<<dim3(static_cast<unsigned int>((total + 255) / 256)),
                        dim3(256), 0, stream>>>(gate_up, y, rows, width);
}

void launch_add_residual(hip_bfloat16* dst, const hip_bfloat16* src,
                         size_t count, hipStream_t stream) {
    add_residual_kernel<<<dim3(static_cast<unsigned int>((count + 255) / 256)),
                          dim3(256), 0, stream>>>(dst, src, count);
}

}  // namespace halo_breeze_ops
