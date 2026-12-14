// Breeze-TTS-2 Audio Codec Decoder (Qwen3TTSTokenizerV2, 12.5 Hz -> 24 kHz)
// MIOpen-free HIP implementation for AMD Strix Halo (gfx1151).
//
// Pipeline:
//   1. SplitResidualVectorQuantizer (1 semantic + 15 acoustic RVQ codebooks -> [512, T])
//   2. pre_conv: CausalConv1d(512 -> 1024, k=3)
//   3. pre_transformer: 8L causal sliding-window (SW=72) transformer (H=512, 16Q/16KV, D=64,
//      FFN=1024 SwiGLU, RoPE 1e4, layer_scale, input_proj 1024->512, output_proj 512->1024)
//   4. 2x upsample stages: CausalTransConv1d(1024->1024, k=2, s=2) + ConvNeXtBlock(1024, dw k=7)
//   5. 4x decoder blocks: SnakeBeta + CausalTransConv1d(rates=[8,5,4,3], k=2*r) +
//      3x ResidualUnit(SnakeBeta + CausalConv1d(k=7, d=1/3/9) + SnakeBeta + Conv1d(k=1))
//   6. Final SnakeBeta(96) + CausalConv1d(96->1, k=7) + clamp(-1, 1)
//
// All 1D convolutions run MIOpen-free via hipBLASLt FP16 GEMM (im2col / col2im) with
// FP32 accumulation, norms, biases, and SnakeBeta. Supports both full-sequence and
// streaming chunked decode with left-context overlap (exact causal equivalence).

#include "safetensors_io.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace halo_breeze_codec {
namespace {

constexpr int kNumCodebooks = 16;
constexpr int kCbSize = 2048;
constexpr int kCbDim = 256;
constexpr int kQuantOutDim = 512;
constexpr int kLatentDim = 1024;
constexpr int kTfLayers = 8;
constexpr int kTfHidden = 512;
constexpr int kTfFfn = 1024;
constexpr int kTfHeads = 16;
constexpr int kTfHeadDim = 64;
constexpr int kTfQDim = kTfHeads * kTfHeadDim;  // 1024
constexpr int kTfWindow = 72;
constexpr float kTfRmsEps = 1.0e-5f;
constexpr float kTfRopeTheta = 10000.0f;
constexpr float kTfAttnScale = 0.125f;  // 1 / sqrt(64)
constexpr int kTotalUpsample = 1920;    // 2 * 2 * 8 * 5 * 4 * 3

__device__ __forceinline__ float f16f(__half x) { return __half2float(x); }

// ── hipBLASLt FP16 GEMM (FP32 accumulate) ──────────────────────────────────
// Row-major C[M, N] = A[M, K] * B[N, K]^T  (transB=T) or A[M, K] * B[K, N] (transB=N)
static int lt_gemm_f16(hipblasLtHandle_t lt, hipStream_t stream,
                       void* ws, size_t ws_bytes,
                       const __half* A, const __half* B, __half* C,
                       int M, int N, int K, bool trans_a, bool trans_b) {
    // Row-major C[M,N] -> Col-major C^T[N,M] = op(B^T) * op(A^T)
    // If row-major A is [M,K] (trans_a=false), A^T is col-major [K,M] (op=N, lda=K).
    // If row-major A is [K,M] (trans_a=true),  A^T is col-major [M,K] (op=T, lda=M).
    // If row-major B is [N,K] (trans_b=true),  B^T is col-major [K,N] (op=T, ldb=K).
    // If row-major B is [K,N] (trans_b=false), B^T is col-major [N,K] (op=N, ldb=N).
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t lb = nullptr, la = nullptr, lc = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    hipblasOperation_t op_b = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t op_a = trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    float alpha = 1.0f, beta = 0.0f;

    if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return -1;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a));

    if (trans_b) hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, K, N, K);
    else         hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, N, K, N);
    if (trans_a) hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, M, K, M);
    else         hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, K, M, K);
    hipblasLtMatrixLayoutCreate(&lc, HIP_R_16F, N, M, N);

    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    hipblasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(lt, op, lb, la, lc, lc, pref, 1, &heur, &returned);
    if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
        st = hipblasLtMatmul(lt, op, &alpha, B, lb, A, la, &beta, C, lc, C, lc, &heur.algo, ws, ws_bytes, stream);
    } else {
        st = HIPBLAS_STATUS_NOT_SUPPORTED;
    }
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(lb);
    hipblasLtMatrixLayoutDestroy(la);
    hipblasLtMatrixLayoutDestroy(lc);
    hipblasLtMatmulDescDestroy(op);
    return st == HIPBLAS_STATUS_SUCCESS ? 0 : -1;
}

// ── Elementwise & Conv Kernels (all tensors [C, T] channels-first unless noted) ──

// RVQ lookup: codes [T, 16] int32 -> sem_out [T, 256] f16, aco_out [T, 256] f16
__global__ void rvq_lookup_kernel(
    const int32_t* __restrict__ codes,
    const float* __restrict__ cb_first,       // [2048, 256]
    const float* const* __restrict__ cb_rest, // 15 pointers each [2048, 256]
    __half* __restrict__ sem_out,
    __half* __restrict__ aco_out,
    int T) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= kCbDim) return;
    const int c0 = codes[t * kNumCodebooks + 0];
    sem_out[t * kCbDim + d] = __float2half(cb_first[static_cast<size_t>(c0) * kCbDim + d]);
    float sum = 0.0f;
    for (int q = 0; q < 15; ++q) {
        const int cq = codes[t * kNumCodebooks + (q + 1)];
        sum += cb_rest[q][static_cast<size_t>(cq) * kCbDim + d];
    }
    aco_out[t * kCbDim + d] = __float2half(sum);
}

// Add two [T, C] -> [C, T] transposed
__global__ void add_transpose_tc_to_ct_kernel(
    const __half* __restrict__ a, const __half* __restrict__ b,
    __half* __restrict__ out, int T, int C) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(T) * C) return;
    const int t = static_cast<int>(i / C);
    const int c = static_cast<int>(i % C);
    out[static_cast<size_t>(c) * T + t] = __float2half(f16f(a[i]) + f16f(b[i]));
}

__global__ void transpose_f16_kernel(const __half* __restrict__ in, __half* __restrict__ out, int rows, int cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * cols) return;
    const int r = static_cast<int>(i / cols);
    const int c = static_cast<int>(i % cols);
    out[static_cast<size_t>(c) * rows + r] = in[i];
}

// Add bias [C] to [C, T]
__global__ void add_bias_ct_kernel(__half* __restrict__ x, const float* __restrict__ bias, int C, int T) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(C) * T) return;
    const int c = static_cast<int>(i / T);
    x[i] = __float2half(f16f(x[i]) + bias[c]);
}

// Add bias [C] to [T, C]
__global__ void add_bias_tc_kernel(__half* __restrict__ x, const float* __restrict__ bias, int T, int C) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(T) * C) return;
    const int c = static_cast<int>(i % C);
    x[i] = __float2half(f16f(x[i]) + bias[c]);
}

// Causal 1D im2col: x [Cin, T] -> col [Cin * K, T] (row-major), with left-pad = (K-1)*dilation
__global__ void causal_im2col_1d_kernel(
    const __half* __restrict__ x, __half* __restrict__ col,
    int Cin, int T, int K, int dilation) {
    const size_t total = static_cast<size_t>(Cin) * K * T;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx % T);
    const size_t ck = idx / T;
    const int k = static_cast<int>(ck % K);
    const int c = static_cast<int>(ck / K);
    const int pad = (K - 1) * dilation;
    const int src_t = t + k * dilation - pad;
    col[idx] = (src_t >= 0 && src_t < T) ? x[static_cast<size_t>(c) * T + src_t] : __float2half(0.0f);
}

// Causal 1D col2im for ConvTranspose1d(stride=S, kernel=K, right_pad=K-S):
// col_out [Cout * K, Tin] -> y [Cout, Tin * S] + bias[Cout]
__global__ void causal_col2im_1d_kernel(
    const __half* __restrict__ col, const float* __restrict__ bias,
    __half* __restrict__ y, int Cout, int Tin, int K, int S) {
    const int Tout = Tin * S;
    const size_t total = static_cast<size_t>(Cout) * Tout;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tout = static_cast<int>(idx % Tout);
    const int c = static_cast<int>(idx / Tout);
    float acc = bias ? bias[c] : 0.0f;
    // Output position tout = tin * S + k -> tin = (tout - k) / S for valid (tout - k) % S == 0
    for (int k = 0; k < K; ++k) {
        const int num = tout - k;
        if (num >= 0 && (num % S) == 0) {
            const int tin = num / S;
            if (tin < Tin) {
                acc += f16f(col[(static_cast<size_t>(c) * K + k) * Tin + tin]);
            }
        }
    }
    y[idx] = __float2half(acc);
}

// Causal depthwise Conv1d (groups = C, k = 7, dilation = 1): x [C, T] -> y [C, T]
__global__ void causal_dwconv1d_kernel(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const float* __restrict__ bias, __half* __restrict__ y,
    int C, int T, int K) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * T) return;
    const int t = static_cast<int>(idx % T);
    const int c = static_cast<int>(idx / T);
    const int pad = K - 1;
    float acc = bias ? bias[c] : 0.0f;
    for (int k = 0; k < K; ++k) {
        const int src_t = t + k - pad;
        if (src_t >= 0 && src_t < T) {
            acc = fmaf(f16f(w[static_cast<size_t>(c) * K + k]), f16f(x[static_cast<size_t>(c) * T + src_t]), acc);
        }
    }
    y[idx] = __float2half(acc);
}

// SnakeBeta activation on [C, T]: y = x + (1 / (exp(beta) + 1e-9)) * sin^2(x * exp(alpha))
__global__ void snake_beta_ct_kernel(
    const __half* __restrict__ x, const float* __restrict__ alpha,
    const float* __restrict__ beta, __half* __restrict__ y, int C, int T) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * T) return;
    const int c = static_cast<int>(idx / T);
    const float xv = f16f(x[idx]);
    const float a = expf(alpha[c]);
    const float b = expf(beta[c]);
    const float s = sinf(xv * a);
    y[idx] = __float2half(xv + (s * s) / (b + 1.0e-9f));
}

// LayerNorm on [T, C] with F32 weight/bias, eps=1e-6
__global__ void layernorm_tc_kernel(
    const __half* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, int T, int C) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s1[256], s2[256];
    float sum = 0.0f, sum2 = 0.0f;
    const __half* row = x + static_cast<size_t>(t) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = f16f(row[c]);
        sum += v;
        sum2 += v * v;
    }
    s1[threadIdx.x] = sum;
    s2[threadIdx.x] = sum2;
    __syncthreads();
    for (unsigned int st = blockDim.x / 2; st; st >>= 1) {
        if (threadIdx.x < st) { s1[threadIdx.x] += s1[threadIdx.x + st]; s2[threadIdx.x] += s2[threadIdx.x + st]; }
        __syncthreads();
    }
    const float mean = s1[0] / static_cast<float>(C);
    const float var = fmaxf(s2[0] / static_cast<float>(C) - mean * mean, 0.0f);
    const float inv = rsqrtf(var + 1.0e-6f);
    __half* out = y + static_cast<size_t>(t) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        out[c] = __float2half((f16f(row[c]) - mean) * inv * w[c] + b[c]);
    }
}

// Exact GELU (erf) on [N] f16
__global__ void gelu_exact_f16_kernel(__half* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = f16f(x[i]);
    x[i] = __float2half(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Residual add with gamma [C]: dst[C, T] += gamma[C] * src_tc[T, C]^T
__global__ void convnext_gamma_add_kernel(
    __half* __restrict__ dst_ct, const __half* __restrict__ src_tc,
    const float* __restrict__ gamma, int C, int T) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(C) * T) return;
    const int t = static_cast<int>(idx % T);
    const int c = static_cast<int>(idx / T);
    dst_ct[idx] = __float2half(f16f(dst_ct[idx]) + gamma[c] * f16f(src_tc[static_cast<size_t>(t) * C + c]));
}

__global__ void add_f16_kernel(__half* __restrict__ dst, const __half* __restrict__ src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(f16f(dst[i]) + f16f(src[i]));
}

__global__ void clamp_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fminf(1.0f, fmaxf(-1.0f, f16f(in[i])));
}

// ── Pre-Transformer Kernels (8L, H=512, 16H, D=64, SW=72) ──────────────────
__global__ void tf_rmsnorm_kernel(const __half* __restrict__ x, const float* __restrict__ w,
                                  __half* __restrict__ y, int T, int C) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float red[256];
    const __half* row = x + static_cast<size_t>(t) * C;
    float s = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = f16f(row[c]);
        s = fmaf(v, v, s);
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (unsigned int st = blockDim.x / 2; st; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(C) + kTfRmsEps);
    __half* out = y + static_cast<size_t>(t) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        out[c] = __float2half(f16f(row[c]) * inv * w[c]);
    }
}

__global__ void tf_rope_qk_kernel(__half* __restrict__ q, __half* __restrict__ k, int T) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;  // 0..31 (half of 64)
    if (t >= T || h >= kTfHeads || d >= 32) return;
    const float inv_freq = powf(kTfRopeTheta, -static_cast<float>(2 * d) / 64.0f);
    const float angle = static_cast<float>(t) * inv_freq;
    const float cs = cosf(angle), sn = sinf(angle);
    const size_t base = (static_cast<size_t>(t) * kTfHeads + h) * kTfHeadDim;
    const float qa = f16f(q[base + d]), qb = f16f(q[base + d + 32]);
    q[base + d]      = __float2half(qa * cs - qb * sn);
    q[base + d + 32] = __float2half(qb * cs + qa * sn);
    const float ka = f16f(k[base + d]), kb = f16f(k[base + d + 32]);
    k[base + d]      = __float2half(ka * cs - kb * sn);
    k[base + d + 32] = __float2half(kb * cs + ka * sn);
}

// Causal sliding-window (SW=72) MHA (16H, D=64)
__global__ void tf_sw_attn_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
    __half* __restrict__ out, int T) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    if (qi >= T || h >= kTfHeads || d >= kTfHeadDim) return;

    const float qv = f16f(q[(static_cast<size_t>(qi) * kTfHeads + h) * kTfHeadDim + d]);
    const int k_start = (qi - kTfWindow + 1 > 0) ? (qi - kTfWindow + 1) : 0;
    __shared__ float s_dot[64];
    float m_prev = -INFINITY, l_prev = 0.0f, acc = 0.0f;
    for (int ki = k_start; ki <= qi; ++ki) {
        const size_t idx = (static_cast<size_t>(ki) * kTfHeads + h) * kTfHeadDim + d;
        s_dot[d] = qv * f16f(k[idx]);
        __syncthreads();
        for (int st = 32; st; st >>= 1) {
            if (d < st) s_dot[d] += s_dot[d + st];
            __syncthreads();
        }
        const float score = s_dot[0] * kTfAttnScale;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float p = expf(score - m_new);
        l_prev = l_prev * alpha + p;
        acc = acc * alpha + p * f16f(v[idx]);
        m_prev = m_new;
        __syncthreads();
    }
    out[(static_cast<size_t>(qi) * kTfHeads + h) * kTfHeadDim + d] = __float2half(acc / fmaxf(l_prev, 1e-12f));
}

__global__ void tf_swiglu_kernel(const __half* __restrict__ gate, const __half* __restrict__ up,
                                 __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = f16f(gate[i]);
    const float u = f16f(up[i]);
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void tf_layerscale_add_kernel(__half* __restrict__ dst, const __half* __restrict__ src,
                                         const float* __restrict__ scale, int T, int C) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(T) * C) return;
    const int c = static_cast<int>(i % C);
    dst[i] = __float2half(f16f(dst[i]) + f16f(src[i]) * scale[c]);
}

// ── Structs ────────────────────────────────────────────────────────────────
struct TfLayer {
    float* input_norm = nullptr;
    float* post_norm = nullptr;
    float* attn_scale = nullptr;
    float* mlp_scale = nullptr;
    __half *q_w = nullptr, *k_w = nullptr, *v_w = nullptr, *o_w = nullptr;
    __half *gate_w = nullptr, *up_w = nullptr, *down_w = nullptr;
};

struct ConvNeXtBlock {
    __half* dw_w = nullptr;      // [1024, 1, 7]
    float* dw_b = nullptr;       // [1024]
    float* norm_w = nullptr;     // [1024]
    float* norm_b = nullptr;     // [1024]
    __half* pw1_w = nullptr;     // [4096, 1024]
    float* pw1_b = nullptr;      // [4096]
    __half* pw2_w = nullptr;     // [1024, 4096]
    float* pw2_b = nullptr;      // [1024]
    float* gamma = nullptr;      // [1024]
};

struct UpsampleStage {
    __half* tconv_w = nullptr;   // [1024, 1024, 2] (Cin, Cout, K)
    float* tconv_b = nullptr;    // [1024]
    ConvNeXtBlock cnext;
};

struct ResUnit {
    float *a1 = nullptr, *b1 = nullptr, *a2 = nullptr, *b2 = nullptr;
    __half *c1_w = nullptr, *c2_w = nullptr;
    float *c1_b = nullptr, *c2_b = nullptr;
    int dilation = 1;
};

struct DecBlock {
    int cin = 0, cout = 0, stride = 0, k_tconv = 0;
    float *a0 = nullptr, *b0 = nullptr;
    __half* tconv_w = nullptr;   // [cin, cout, k_tconv]
    float* tconv_b = nullptr;    // [cout]
    ResUnit res[3];
};

}  // namespace

struct CodecDecoderState {
    std::vector<void*> owned;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;

    // Quantizer
    float* cb_first = nullptr;
    float** d_cb_rest = nullptr;
    __half* rvq_first_out = nullptr;   // [512, 256]
    __half* rvq_rest_out = nullptr;    // [512, 256]

    // Pre-conv (512 -> 1024, k=3)
    __half* pre_conv_w = nullptr;
    float* pre_conv_b = nullptr;

    // Pre-transformer
    __half* tf_in_w = nullptr;
    float* tf_in_b = nullptr;
    TfLayer tf[kTfLayers];
    float* tf_norm_w = nullptr;
    __half* tf_out_w = nullptr;
    float* tf_out_b = nullptr;

    // Upsample (2 stages)
    UpsampleStage up[2];

    // Decoder head/blocks/tail
    __half* dec0_w = nullptr;    // [1536, 1024, 7]
    float* dec0_b = nullptr;
    DecBlock dec[4];
    float *dec5_a = nullptr, *dec5_b = nullptr;
    __half* dec6_w = nullptr;    // [1, 96, 7]
    float* dec6_b = nullptr;

    // Dynamic scratch buffers (resized lazily to max_frames)
    int cap_frames = 0;
    __half *buf_a = nullptr, *buf_b = nullptr, *buf_c = nullptr, *buf_col = nullptr;
    __half *tf_q = nullptr, *tf_k = nullptr, *tf_v = nullptr, *tf_att = nullptr;
    __half *tf_g = nullptr, *tf_u = nullptr;
    int32_t* d_codes = nullptr;
    float* d_pcm = nullptr;

    ~CodecDecoderState() {
        free_scratch();
        if (lt) hipblasLtDestroy(lt);
        for (void* p : owned) hipFree(p);
    }

    void free_scratch() {
        auto ff = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
        ff(buf_a); ff(buf_b); ff(buf_c); ff(buf_col);
        ff(tf_q); ff(tf_k); ff(tf_v); ff(tf_att); ff(tf_g); ff(tf_u);
        ff(d_codes); ff(d_pcm);
        cap_frames = 0;
    }

    bool ensure_scratch(int frames) {
        if (frames <= cap_frames) return true;
        free_scratch();
        cap_frames = std::max(frames, 64);
        // Peak intermediate size: after dec[3] (T = frames * 1920, C = 96 -> 184320*frames f16)
        // Peak col size: dec[3].res (C=96, K=7, T=1920*frames -> 672*1920*frames f16 = 2.58 MB/frame)
        // Or dec[0].res (C=768, K=7, T=32*frames -> 172032*frames f16)
        // Or dec[1].tconv col (Cout=384, K=10, Tin=32*frames -> 122880*frames)
        // Or dec[2].tconv col (Cout=192, K=8, Tin=160*frames -> 245760*frames)
        // Or dec[3].tconv col (Cout=96, K=6, Tin=640*frames -> 368640*frames)
        // Or dec[2].res col (C=192, K=7, T=640*frames -> 860160*frames)
        // Or dec[3].res col (C=96, K=7, T=1920*frames -> 1290240*frames = 2.58 MB/frame)
        const size_t max_act = static_cast<size_t>(cap_frames) * 1920 * 96;  // 184320 * cap_frames
        const size_t max_col = static_cast<size_t>(cap_frames) * 1920 * 96 * 7;  // ~2.58 MB/frame
        auto al = [](auto*& p, size_t count) -> bool {
            return hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(*p)) == hipSuccess;
        };
        if (!al(buf_a, max_act) || !al(buf_b, max_act) || !al(buf_c, max_act) || !al(buf_col, max_col) ||
            !al(tf_q, cap_frames * 1024) || !al(tf_k, cap_frames * 1024) || !al(tf_v, cap_frames * 1024) ||
            !al(tf_att, cap_frames * 1024) || !al(tf_g, cap_frames * 1024) || !al(tf_u, cap_frames * 1024) ||
            !al(d_codes, cap_frames * kNumCodebooks) || !al(d_pcm, cap_frames * kTotalUpsample)) {
            free_scratch();
            return false;
        }
        return true;
    }

    bool load(const char* safetensors_path) {
        HaloStFile st;
        if (!st.open_file(safetensors_path)) {
            std::fprintf(stderr, "[breeze-codec] failed to open %s\n", safetensors_path);
            return false;
        }
        // Quantizer codebooks
        cb_first = st.upload<float>(owned, "decoder.quantizer.rvq_first.vq.layers.0._codebook.codebook");
        std::vector<float*> h_rest(15);
        for (int q = 0; q < 15; ++q) {
            h_rest[q] = st.upload<float>(owned, "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(q) + "._codebook.codebook");
            if (!h_rest[q]) return false;
        }
        HALO_HIP_CHECK(hipMalloc(&d_cb_rest, 15 * sizeof(float*)));
        owned.push_back(d_cb_rest);
        HALO_HIP_CHECK(hipMemcpy(d_cb_rest, h_rest.data(), 15 * sizeof(float*), hipMemcpyHostToDevice));
        rvq_first_out = st.upload<__half>(owned, "decoder.quantizer.rvq_first.output_proj.weight");
        rvq_rest_out = st.upload<__half>(owned, "decoder.quantizer.rvq_rest.output_proj.weight");

        // Pre-conv
        pre_conv_w = st.upload<__half>(owned, "decoder.pre_conv.conv.weight");
        pre_conv_b = st.upload<float>(owned, "decoder.pre_conv.conv.bias");

        // Pre-transformer
        tf_in_w = st.upload<__half>(owned, "decoder.pre_transformer.input_proj.weight");
        tf_in_b = st.upload<float>(owned, "decoder.pre_transformer.input_proj.bias");
        tf_norm_w = st.upload<float>(owned, "decoder.pre_transformer.norm.weight");
        tf_out_w = st.upload<__half>(owned, "decoder.pre_transformer.output_proj.weight");
        tf_out_b = st.upload<float>(owned, "decoder.pre_transformer.output_proj.bias");
        for (int i = 0; i < kTfLayers; ++i) {
            const std::string p = "decoder.pre_transformer.layers." + std::to_string(i);
            auto& L = tf[i];
            L.input_norm = st.upload<float>(owned, p + ".input_layernorm.weight");
            L.post_norm = st.upload<float>(owned, p + ".post_attention_layernorm.weight");
            L.attn_scale = st.upload<float>(owned, p + ".self_attn_layer_scale.scale");
            L.mlp_scale = st.upload<float>(owned, p + ".mlp_layer_scale.scale");
            L.q_w = st.upload<__half>(owned, p + ".self_attn.q_proj.weight");
            L.k_w = st.upload<__half>(owned, p + ".self_attn.k_proj.weight");
            L.v_w = st.upload<__half>(owned, p + ".self_attn.v_proj.weight");
            L.o_w = st.upload<__half>(owned, p + ".self_attn.o_proj.weight");
            L.gate_w = st.upload<__half>(owned, p + ".mlp.gate_proj.weight");
            L.up_w = st.upload<__half>(owned, p + ".mlp.up_proj.weight");
            L.down_w = st.upload<__half>(owned, p + ".mlp.down_proj.weight");
            if (!L.input_norm || !L.q_w || !L.down_w) return false;
        }

        // Upsample stages
        for (int s = 0; s < 2; ++s) {
            const std::string p = "decoder.upsample." + std::to_string(s);
            up[s].tconv_w = st.upload<__half>(owned, p + ".0.conv.weight");
            up[s].tconv_b = st.upload<float>(owned, p + ".0.conv.bias");
            auto& cn = up[s].cnext;
            cn.dw_w = st.upload<__half>(owned, p + ".1.dwconv.conv.weight");
            cn.dw_b = st.upload<float>(owned, p + ".1.dwconv.conv.bias");
            cn.norm_w = st.upload<float>(owned, p + ".1.norm.weight");
            cn.norm_b = st.upload<float>(owned, p + ".1.norm.bias");
            cn.pw1_w = st.upload<__half>(owned, p + ".1.pwconv1.weight");
            cn.pw1_b = st.upload<float>(owned, p + ".1.pwconv1.bias");
            cn.pw2_w = st.upload<__half>(owned, p + ".1.pwconv2.weight");
            cn.pw2_b = st.upload<float>(owned, p + ".1.pwconv2.bias");
            cn.gamma = st.upload<float>(owned, p + ".1.gamma");
            if (!up[s].tconv_w || !cn.dw_w || !cn.pw2_w) return false;
        }

        // Decoder convs
        dec0_w = st.upload<__half>(owned, "decoder.decoder.0.conv.weight");
        dec0_b = st.upload<float>(owned, "decoder.decoder.0.conv.bias");
        const int rates[4] = {8, 5, 4, 3};
        const int dims[5] = {1536, 768, 384, 192, 96};
        const int dils[3] = {1, 3, 9};
        for (int b = 0; b < 4; ++b) {
            const std::string p = "decoder.decoder." + std::to_string(b + 1) + ".block";
            auto& D = dec[b];
            D.cin = dims[b]; D.cout = dims[b + 1]; D.stride = rates[b]; D.k_tconv = 2 * rates[b];
            D.a0 = st.upload<float>(owned, p + ".0.alpha");
            D.b0 = st.upload<float>(owned, p + ".0.beta");
            D.tconv_w = st.upload<__half>(owned, p + ".1.conv.weight");
            D.tconv_b = st.upload<float>(owned, p + ".1.conv.bias");
            for (int r = 0; r < 3; ++r) {
                const std::string rp = p + "." + std::to_string(r + 2);
                auto& R = D.res[r];
                R.dilation = dils[r];
                R.a1 = st.upload<float>(owned, rp + ".act1.alpha");
                R.b1 = st.upload<float>(owned, rp + ".act1.beta");
                R.c1_w = st.upload<__half>(owned, rp + ".conv1.conv.weight");
                R.c1_b = st.upload<float>(owned, rp + ".conv1.conv.bias");
                R.a2 = st.upload<float>(owned, rp + ".act2.alpha");
                R.b2 = st.upload<float>(owned, rp + ".act2.beta");
                R.c2_w = st.upload<__half>(owned, rp + ".conv2.conv.weight");
                R.c2_b = st.upload<float>(owned, rp + ".conv2.conv.bias");
                if (!R.a1 || !R.c1_w || !R.c2_w) return false;
            }
        }
        dec5_a = st.upload<float>(owned, "decoder.decoder.5.alpha");
        dec5_b = st.upload<float>(owned, "decoder.decoder.5.beta");
        dec6_w = st.upload<__half>(owned, "decoder.decoder.6.conv.weight");
        dec6_b = st.upload<float>(owned, "decoder.decoder.6.conv.bias");
        if (!cb_first || !dec0_w || !dec6_w) return false;

        HALO_HIP_CHECK(hipMalloc(&lt_ws, lt_ws_bytes));
        owned.push_back(lt_ws);
        if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS) return false;
        return true;
    }

    // Causal Conv1d: x [Cin, T] -> y [Cout, T] via im2col + hipBLASLt
    int run_causal_conv1d(const __half* x, const __half* w, const float* bias, __half* y,
                          int Cin, int Cout, int T, int K, int dilation, hipStream_t stream) {
        if (K == 1) {
            // y[Cout, T] = w[Cout, Cin] * x[Cin, T]
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, w, x, y, Cout, T, Cin, false, false) != 0) return -1;
        } else {
            const size_t col_n = static_cast<size_t>(Cin) * K * T;
            causal_im2col_1d_kernel<<<dim3(static_cast<unsigned int>((col_n + 255) / 256)), dim3(256), 0, stream>>>(
                x, buf_col, Cin, T, K, dilation);
            // y[Cout, T] = w[Cout, Cin*K] * buf_col[Cin*K, T]
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, w, buf_col, y, Cout, T, Cin * K, false, false) != 0) return -1;
        }
        if (bias) {
            const size_t n = static_cast<size_t>(Cout) * T;
            add_bias_ct_kernel<<<dim3(static_cast<unsigned int>((n + 255) / 256)), dim3(256), 0, stream>>>(y, bias, Cout, T);
        }
        return 0;
    }

    // Causal TransConv1d: x [Cin, Tin] -> y [Cout, Tin * S] via hipBLASLt + col2im
    // w layout from PyTorch ConvTranspose1d: [Cin, Cout, K] -> viewed as [Cin, Cout*K]
    int run_causal_tconv1d(const __half* x, const __half* w, const float* bias, __half* y,
                           int Cin, int Cout, int Tin, int K, int S, hipStream_t stream) {
        // buf_col[Cout*K, Tin] = w[Cin, Cout*K]^T * x[Cin, Tin]
        if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, w, x, buf_col, Cout * K, Tin, Cin, true, false) != 0) return -1;
        const size_t n = static_cast<size_t>(Cout) * Tin * S;
        causal_col2im_1d_kernel<<<dim3(static_cast<unsigned int>((n + 255) / 256)), dim3(256), 0, stream>>>(
            buf_col, bias, y, Cout, Tin, K, S);
        return 0;
    }

    // Decode `T` frames of [T, 16] int32 codes -> `T * 1920` f32 samples in `h_pcm_out`.
    int decode(const int32_t* h_codes, int T, float* h_pcm_out, hipStream_t stream) {
        if (T <= 0) return 0;
        if (!ensure_scratch(T)) return -1;
        HALO_HIP_CHECK(hipMemcpyAsync(d_codes, h_codes, static_cast<size_t>(T) * kNumCodebooks * sizeof(int32_t),
                                      hipMemcpyHostToDevice, stream));

        // 1. RVQ lookup + output projections -> buf_a [512, T]
        rvq_lookup_kernel<<<dim3(T), dim3(kCbDim), 0, stream>>>(d_codes, cb_first, d_cb_rest, tf_q, tf_k, T);
        // tf_v [T, 512] = tf_q [T, 256] * rvq_first_out[512, 256]^T
        if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, tf_q, rvq_first_out, tf_v, T, kQuantOutDim, kCbDim, false, true) != 0) return -1;
        if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, tf_k, rvq_rest_out, tf_att, T, kQuantOutDim, kCbDim, false, true) != 0) return -1;
        add_transpose_tc_to_ct_kernel<<<dim3((T * kQuantOutDim + 255) / 256), dim3(256), 0, stream>>>(
            tf_v, tf_att, buf_a, T, kQuantOutDim);

        // 2. pre_conv: [512, T] -> buf_b [1024, T] -> transpose to buf_a [T, 1024]
        if (run_causal_conv1d(buf_a, pre_conv_w, pre_conv_b, buf_b, 512, 1024, T, 3, 1, stream) != 0) return -1;
        transpose_f16_kernel<<<dim3((T * 1024 + 255) / 256), dim3(256), 0, stream>>>(buf_b, buf_a, 1024, T);

        // 3. pre_transformer: input_proj [T, 1024] -> buf_b [T, 512]
        if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_a, tf_in_w, buf_b, T, kTfHidden, 1024, false, true) != 0) return -1;
        add_bias_tc_kernel<<<dim3((T * kTfHidden + 255) / 256), dim3(256), 0, stream>>>(buf_b, tf_in_b, T, kTfHidden);

        for (int i = 0; i < kTfLayers; ++i) {
            const auto& L = tf[i];
            tf_rmsnorm_kernel<<<dim3(T), dim3(256), 0, stream>>>(buf_b, L.input_norm, buf_c, T, kTfHidden);
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, L.q_w, tf_q, T, kTfQDim, kTfHidden, false, true) != 0) return -1;
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, L.k_w, tf_k, T, kTfQDim, kTfHidden, false, true) != 0) return -1;
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, L.v_w, tf_v, T, kTfQDim, kTfHidden, false, true) != 0) return -1;
            tf_rope_qk_kernel<<<dim3(T, kTfHeads), dim3(32), 0, stream>>>(tf_q, tf_k, T);
            tf_sw_attn_kernel<<<dim3(T, kTfHeads), dim3(kTfHeadDim), 0, stream>>>(tf_q, tf_k, tf_v, tf_att, T);
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, tf_att, L.o_w, buf_c, T, kTfHidden, kTfQDim, false, true) != 0) return -1;
            tf_layerscale_add_kernel<<<dim3((T * kTfHidden + 255) / 256), dim3(256), 0, stream>>>(
                buf_b, buf_c, L.attn_scale, T, kTfHidden);

            tf_rmsnorm_kernel<<<dim3(T), dim3(256), 0, stream>>>(buf_b, L.post_norm, buf_c, T, kTfHidden);
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, L.gate_w, tf_g, T, kTfFfn, kTfHidden, false, true) != 0) return -1;
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, L.up_w, tf_u, T, kTfFfn, kTfHidden, false, true) != 0) return -1;
            tf_swiglu_kernel<<<dim3((T * kTfFfn + 255) / 256), dim3(256), 0, stream>>>(tf_g, tf_u, tf_g, static_cast<size_t>(T) * kTfFfn);
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, tf_g, L.down_w, buf_c, T, kTfHidden, kTfFfn, false, true) != 0) return -1;
            tf_layerscale_add_kernel<<<dim3((T * kTfHidden + 255) / 256), dim3(256), 0, stream>>>(
                buf_b, buf_c, L.mlp_scale, T, kTfHidden);
        }
        tf_rmsnorm_kernel<<<dim3(T), dim3(256), 0, stream>>>(buf_b, tf_norm_w, buf_c, T, kTfHidden);
        if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, tf_out_w, buf_a, T, 1024, kTfHidden, false, true) != 0) return -1;
        add_bias_tc_kernel<<<dim3((T * 1024 + 255) / 256), dim3(256), 0, stream>>>(buf_a, tf_out_b, T, 1024);
        // Transpose [T, 1024] -> buf_b [1024, T]
        transpose_f16_kernel<<<dim3((T * 1024 + 255) / 256), dim3(256), 0, stream>>>(buf_a, buf_b, T, 1024);

        // 4. 2x Upsample stages (stride 2 each -> T * 4)
        int cur_T = T;
        __half* cur = buf_b;
        __half* nxt = buf_a;
        for (int s = 0; s < 2; ++s) {
            if (run_causal_tconv1d(cur, up[s].tconv_w, up[s].tconv_b, nxt, 1024, 1024, cur_T, 2, 2, stream) != 0) return -1;
            cur_T *= 2;
            std::swap(cur, nxt);
            // ConvNeXtBlock on cur [1024, cur_T]
            const auto& cn = up[s].cnext;
            causal_dwconv1d_kernel<<<dim3((cur_T * 1024 + 255) / 256), dim3(256), 0, stream>>>(
                cur, cn.dw_w, cn.dw_b, buf_c, 1024, cur_T, 7);
            transpose_f16_kernel<<<dim3((cur_T * 1024 + 255) / 256), dim3(256), 0, stream>>>(buf_c, nxt, 1024, cur_T);
            layernorm_tc_kernel<<<dim3(cur_T), dim3(256), 0, stream>>>(nxt, cn.norm_w, cn.norm_b, buf_c, cur_T, 1024);
            // pw1 [cur_T, 1024] -> buf_col [cur_T, 4096]
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_c, cn.pw1_w, buf_col, cur_T, 4096, 1024, false, true) != 0) return -1;
            add_bias_tc_kernel<<<dim3((cur_T * 4096 + 255) / 256), dim3(256), 0, stream>>>(buf_col, cn.pw1_b, cur_T, 4096);
            gelu_exact_f16_kernel<<<dim3((cur_T * 4096 + 255) / 256), dim3(256), 0, stream>>>(buf_col, static_cast<size_t>(cur_T) * 4096);
            // pw2 [cur_T, 4096] -> nxt [cur_T, 1024]
            if (lt_gemm_f16(lt, stream, lt_ws, lt_ws_bytes, buf_col, cn.pw2_w, nxt, cur_T, 1024, 4096, false, true) != 0) return -1;
            add_bias_tc_kernel<<<dim3((cur_T * 1024 + 255) / 256), dim3(256), 0, stream>>>(nxt, cn.pw2_b, cur_T, 1024);
            convnext_gamma_add_kernel<<<dim3((cur_T * 1024 + 255) / 256), dim3(256), 0, stream>>>(
                cur, nxt, cn.gamma, 1024, cur_T);
        }

        // 5. Decoder head conv (1024 -> 1536, k=7)
        if (run_causal_conv1d(cur, dec0_w, dec0_b, nxt, 1024, 1536, cur_T, 7, 1, stream) != 0) return -1;
        std::swap(cur, nxt);

        // 4 Decoder upsample blocks (rates 8, 5, 4, 3 -> cur_T * 480 = T * 1920)
        for (int b = 0; b < 4; ++b) {
            const auto& D = dec[b];
            const size_t n_in = static_cast<size_t>(D.cin) * cur_T;
            snake_beta_ct_kernel<<<dim3(static_cast<unsigned int>((n_in + 255) / 256)), dim3(256), 0, stream>>>(
                cur, D.a0, D.b0, buf_c, D.cin, cur_T);
            if (run_causal_tconv1d(buf_c, D.tconv_w, D.tconv_b, nxt, D.cin, D.cout, cur_T, D.k_tconv, D.stride, stream) != 0) return -1;
            cur_T *= D.stride;
            std::swap(cur, nxt);

            const size_t n_out = static_cast<size_t>(D.cout) * cur_T;
            for (int r = 0; r < 3; ++r) {
                const auto& R = D.res[r];
                snake_beta_ct_kernel<<<dim3(static_cast<unsigned int>((n_out + 255) / 256)), dim3(256), 0, stream>>>(
                    cur, R.a1, R.b1, buf_c, D.cout, cur_T);
                if (run_causal_conv1d(buf_c, R.c1_w, R.c1_b, nxt, D.cout, D.cout, cur_T, 7, R.dilation, stream) != 0) return -1;
                snake_beta_ct_kernel<<<dim3(static_cast<unsigned int>((n_out + 255) / 256)), dim3(256), 0, stream>>>(
                    nxt, R.a2, R.b2, buf_c, D.cout, cur_T);
                if (run_causal_conv1d(buf_c, R.c2_w, R.c2_b, nxt, D.cout, D.cout, cur_T, 1, 1, stream) != 0) return -1;
                add_f16_kernel<<<dim3(static_cast<unsigned int>((n_out + 255) / 256)), dim3(256), 0, stream>>>(cur, nxt, n_out);
            }
        }

        // 6. Final SnakeBeta(96) + CausalConv1d(96 -> 1, k=7) + clamp(-1, 1)
        const size_t n_final = static_cast<size_t>(96) * cur_T;
        snake_beta_ct_kernel<<<dim3(static_cast<unsigned int>((n_final + 255) / 256)), dim3(256), 0, stream>>>(
            cur, dec5_a, dec5_b, buf_c, 96, cur_T);
        if (run_causal_conv1d(buf_c, dec6_w, dec6_b, nxt, 96, 1, cur_T, 7, 1, stream) != 0) return -1;
        clamp_to_f32_kernel<<<dim3(static_cast<unsigned int>((cur_T + 255) / 256)), dim3(256), 0, stream>>>(
            nxt, d_pcm, cur_T);

        HALO_HIP_CHECK(hipMemcpyAsync(h_pcm_out, d_pcm, static_cast<size_t>(cur_T) * sizeof(float),
                                      hipMemcpyDeviceToHost, stream));
        return 0;
    }
};

}  // namespace halo_breeze_codec
