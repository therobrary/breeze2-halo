// Breeze-TTS-2 Semantic Backbone (Qwen3 28L, H=2048, FFN=6144, 16Q/8KV, D=128)
// for AMD Strix Halo (gfx1151).
//
// - Auto-detects W8A16 (breeze2-hp) or U4A16 g=32 (breeze2-ms) weights.
// - Prefill via on-the-fly dequant + hipBLASLt BF16 GEMMs.
// - Decode step via tuned W8A16/U4A16 GEMV (B=1 and CFG-fused B=2) + Split-K GQA
//   + FP32 lm_head [2052, 2048] + HIP Graph capture (one graph for B=1, one for B=2)!

#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace halo_breeze_ops {
void launch_w8a16_gemv(const int8_t* w, const float* scale,
                       const hip_bfloat16* x, hip_bfloat16* y,
                       int rows, int cols, int batch, hipStream_t stream);
void launch_w8a16_gemv_add(const int8_t* w, const float* scale,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, int batch, hipStream_t stream);
void launch_w8a16_gate_up_swiglu(const int8_t* w_gu, const float* scale_gu,
                                 const hip_bfloat16* x, hip_bfloat16* y,
                                 int ffn, int cols, int batch, hipStream_t stream);
void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, int batch, hipStream_t stream);
void launch_u4a16_g32_gemv_add(const uint8_t* qw, const __half* scales, const __half* mins,
                               const hip_bfloat16* x, hip_bfloat16* y,
                               int rows, int cols, int batch, hipStream_t stream);
void launch_u4a16_g32_gate_up_swiglu(const uint8_t* qw, const __half* scales, const __half* mins,
                                     const hip_bfloat16* x, hip_bfloat16* y,
                                     int ffn, int cols, int batch, hipStream_t stream);
void launch_f32_head_gemv(const float* w, const hip_bfloat16* x,
                          float* logits, int rows, int cols, int batch,
                          hipStream_t stream);
void launch_w8a16_dequant(const int8_t* w, const float* scale, hip_bfloat16* out,
                          size_t count, int cols, hipStream_t stream);
void launch_u4a16_g32_dequant(const uint8_t* qw, const __half* scales, const __half* mins,
                              hip_bfloat16* out, int rows, int cols, hipStream_t stream);
void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight,
                    hip_bfloat16* y, int rows, int cols, float eps, hipStream_t stream);
void launch_swiglu(const hip_bfloat16* gate_up, hip_bfloat16* y,
                   int rows, int width, hipStream_t stream);
void launch_add_residual(hip_bfloat16* dst, const hip_bfloat16* src,
                         size_t count, hipStream_t stream);
}  // namespace halo_breeze_ops

namespace halo_breeze_bb {
namespace {

constexpr int kLayers = 28;
constexpr int kHidden = 2048;
constexpr int kQHeads = 16;
constexpr int kKVHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;       // 2048
constexpr int kKVDim = kKVHeads * kHeadDim;     // 1024
constexpr int kQKVDim = kQDim + 2 * kKVDim;     // 4096
constexpr int kFfn = 6144;
constexpr int kLmVocab = 2052;
constexpr int kCodebookVocab = 2051;
constexpr int kNumCodebooks = 16;
constexpr int kMaxSeq = 2048;
constexpr float kRmsEps = 1.0e-6f;
constexpr float kRopeTheta = 1000000.0f;
constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ float bf16f(hip_bfloat16 x) { return static_cast<float>(x); }

// Prefill QKV split + QK-RMSNorm + RoPE + KV cache store.
// qkv: [B, S, 4096], k_cache/v_cache: [B, kMaxSeq, 8, 128] for one layer.
__global__ void bb_prefill_qkv_rope_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_cache,
    hip_bfloat16* __restrict__ v_cache,
    int seq_len, int batch) {
    const int s = blockIdx.x;
    const int head_idx = blockIdx.y;  // 0..15=Q, 16..23=K, 24..31=V
    const int b = blockIdx.z;
    const int c = threadIdx.x;        // 0..127
    if (s >= seq_len || b >= batch || c >= kHeadDim) return;

    const hip_bfloat16* row = qkv + (static_cast<size_t>(b) * seq_len + s) * kQKVDim;
    if (head_idx >= kQHeads + kKVHeads) {
        const int vh = head_idx - (kQHeads + kKVHeads);
        v_cache[((static_cast<size_t>(b) * kMaxSeq + s) * kKVHeads + vh) * kHeadDim + c] =
            row[kQDim + kKVDim + vh * kHeadDim + c];
        return;
    }

    const bool is_q = head_idx < kQHeads;
    const int h = is_q ? head_idx : (head_idx - kQHeads);
    const hip_bfloat16* src = is_q ? (row + h * kHeadDim) : (row + kQDim + h * kHeadDim);
    const hip_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    __shared__ float vals[kHeadDim];
    __shared__ float red[kHeadDim];
    const float v = bf16f(src[c]);
    vals[c] = v;
    red[c] = v * v;
    __syncthreads();
    for (int st = kHeadDim / 2; st; st >>= 1) {
        if (c < st) red[c] += red[c + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(kHeadDim) + kRmsEps);
    vals[c] = (v * inv) * bf16f(nw[c]);
    __syncthreads();

    const int half = kHeadDim / 2;
    const int pair = (c < half) ? c : (c - half);
    const float inv_freq = powf(kRopeTheta, -static_cast<float>(2 * pair) / static_cast<float>(kHeadDim));
    const float angle = static_cast<float>(s) * inv_freq;
    const float cs = cosf(angle), sn = sinf(angle);
    const float a = vals[pair], b_val = vals[pair + half];
    const float rot = (c < half) ? (a * cs - b_val * sn) : (b_val * cs + a * sn);

    if (is_q) {
        q_out[((static_cast<size_t>(b) * seq_len + s) * kQHeads + h) * kHeadDim + c] = hip_bfloat16(rot);
    } else {
        k_cache[((static_cast<size_t>(b) * kMaxSeq + s) * kKVHeads + h) * kHeadDim + c] = hip_bfloat16(rot);
    }
}

// Prefill causal GQA attention (16Q/8KV, D=128).
// Grid: (seq_len, kQHeads, batch), Block: 128 threads.
__global__ void bb_prefill_attn_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ out,
    int seq_len, int batch) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;
    if (qi >= seq_len || h >= kQHeads || b >= batch || d >= kHeadDim) return;

    const int kvh = h >> 1;  // 16Q / 8KV = 2 groups
    const float qv = bf16f(q[((static_cast<size_t>(b) * seq_len + qi) * kQHeads + h) * kHeadDim + d]);

    __shared__ float s_dot[kHeadDim];
    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    float acc = 0.0f;

    for (int ki = 0; ki <= qi; ++ki) {
        const size_t kv_idx = ((static_cast<size_t>(b) * kMaxSeq + ki) * kKVHeads + kvh) * kHeadDim + d;
        const float kv = bf16f(k_cache[kv_idx]);
        s_dot[d] = qv * kv;
        __syncthreads();
        for (int st = kHeadDim / 2; st; st >>= 1) {
            if (d < st) s_dot[d] += s_dot[d + st];
            __syncthreads();
        }
        const float score = s_dot[0] * kAttnScale;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float p = expf(score - m_new);
        l_prev = l_prev * alpha + p;
        acc = acc * alpha + p * bf16f(v_cache[kv_idx]);
        m_prev = m_new;
        __syncthreads();
    }
    out[((static_cast<size_t>(b) * seq_len + qi) * kQHeads + h) * kHeadDim + d] =
        hip_bfloat16(acc / fmaxf(l_prev, 1e-12f));
}

// Decode QKV split + QK-RMSNorm + RoPE + KV cache store at *d_pos (HIP-Graph safe!).
// Grid: (32, batch), Block: 128 threads.
__global__ void bb_decode_qkv_rope_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_cache,
    hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos) {
    const int head_idx = blockIdx.x;  // 0..15=Q, 16..23=K, 24..31=V
    const int b = blockIdx.y;
    const int c = threadIdx.x;
    const int pos = *d_pos;

    const hip_bfloat16* row = qkv + static_cast<size_t>(b) * kQKVDim;
    if (head_idx >= kQHeads + kKVHeads) {
        const int vh = head_idx - (kQHeads + kKVHeads);
        v_cache[((static_cast<size_t>(b) * kMaxSeq + pos) * kKVHeads + vh) * kHeadDim + c] =
            row[kQDim + kKVDim + vh * kHeadDim + c];
        return;
    }

    const bool is_q = head_idx < kQHeads;
    const int h = is_q ? head_idx : (head_idx - kQHeads);
    const hip_bfloat16* src = is_q ? (row + h * kHeadDim) : (row + kQDim + h * kHeadDim);
    const hip_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    __shared__ float vals[kHeadDim];
    __shared__ float red[kHeadDim];
    const float v = bf16f(src[c]);
    vals[c] = v;
    red[c] = v * v;
    __syncthreads();
    for (int st = kHeadDim / 2; st; st >>= 1) {
        if (c < st) red[c] += red[c + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(kHeadDim) + kRmsEps);
    vals[c] = (v * inv) * bf16f(nw[c]);
    __syncthreads();

    const int half = kHeadDim / 2;
    const int pair = (c < half) ? c : (c - half);
    const float inv_freq = powf(kRopeTheta, -static_cast<float>(2 * pair) / static_cast<float>(kHeadDim));
    const float angle = static_cast<float>(pos) * inv_freq;
    const float cs = cosf(angle), sn = sinf(angle);
    const float a = vals[pair], b_val = vals[pair + half];
    const float rot = (c < half) ? (a * cs - b_val * sn) : (b_val * cs + a * sn);

    if (is_q) {
        q_out[(static_cast<size_t>(b) * kQHeads + h) * kHeadDim + c] = hip_bfloat16(rot);
    } else {
        k_cache[((static_cast<size_t>(b) * kMaxSeq + pos) * kKVHeads + h) * kHeadDim + c] = hip_bfloat16(rot);
    }
}

// Fast Split-K Decode GQA attention over [0..*d_pos] (HIP-Graph safe).
// Grid: (kQHeads, batch), Block: 256 threads (8 warps = 8 KV chunks in parallel!).
// Eliminates the 1-token-at-a-time serial bottleneck when prefill_len >= 400 (saved voices!).
__global__ void bb_decode_attn_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..7
    const int end_pos = *d_pos;
    const int kvh = h >> 1;

    // Each thread loads 4 elements of q[128] (32 lanes * 4 = 128!)
    const hip_bfloat16* q_ptr = q + (static_cast<size_t>(b) * kQHeads + h) * kHeadDim;
    const float q0 = bf16f(q_ptr[lane * 4 + 0]);
    const float q1 = bf16f(q_ptr[lane * 4 + 1]);
    const float q2 = bf16f(q_ptr[lane * 4 + 2]);
    const float q3 = bf16f(q_ptr[lane * 4 + 3]);

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const size_t base_b = static_cast<size_t>(b) * kMaxSeq;
    for (int ki = warp; ki <= end_pos; ki += 8) {
        const size_t kv_base = ((base_b + ki) * kKVHeads + kvh) * kHeadDim + lane * 4;
        float dot = q0 * bf16f(k_cache[kv_base + 0])
                  + q1 * bf16f(k_cache[kv_base + 1])
                  + q2 * bf16f(k_cache[kv_base + 2])
                  + q3 * bf16f(k_cache[kv_base + 3]);
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
        const float score = dot * kAttnScale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = expf(m_w - m_new);
        const float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        a0 = a0 * alpha + p * bf16f(v_cache[kv_base + 0]);
        a1 = a1 * alpha + p * bf16f(v_cache[kv_base + 1]);
        a2 = a2 * alpha + p * bf16f(v_cache[kv_base + 2]);
        a3 = a3 * alpha + p * bf16f(v_cache[kv_base + 3]);
        m_w = m_new;
    }

    // Merge 8 warps in LDS
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_a[8][kHeadDim];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_a[warp][lane * 4 + 0] = a0;
    s_a[warp][lane * 4 + 1] = a1;
    s_a[warp][lane * 4 + 2] = a2;
    s_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (tid < kHeadDim) {
        float mg = -INFINITY;
        for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - mg);
                lg += s_l[w] * sc;
                acc += s_a[w][tid] * sc;
            }
        }
        out[(static_cast<size_t>(b) * kQHeads + h) * kHeadDim + tid] =
            hip_bfloat16(acc / fmaxf(lg, 1e-12f));
    }
}

// Sum 16-codebook embeddings for a frame: frame[16] -> out[batch, 2048] BF16.
__global__ void bb_embed_frame_kernel(
    const hip_bfloat16* __restrict__ audio_embed,
    const int32_t* __restrict__ frame,
    hip_bfloat16* __restrict__ out,
    int batch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kHidden) return;
    float sum = 0.0f;
    #pragma unroll
    for (int cb = 0; cb < kNumCodebooks; ++cb) {
        const int tok = frame[cb];
        const int idx = cb * kCodebookVocab + tok;
        sum += bf16f(audio_embed[static_cast<size_t>(idx) * kHidden + c]);
    }
    const hip_bfloat16 v = hip_bfloat16(sum);
    for (int b = 0; b < batch; ++b) {
        out[static_cast<size_t>(b) * kHidden + c] = v;
    }
}

struct BbLinear {
    int rows = 0, cols = 0;
    bool is_u4 = false;
    int8_t* w8 = nullptr;
    float* scale8 = nullptr;
    uint8_t* qw4 = nullptr;
    __half* scales4 = nullptr;
    __half* mins4 = nullptr;
};

struct BbLayer {
    BbLinear qkv, o_proj, gate_up, down_proj;
    hip_bfloat16* input_norm = nullptr;
    hip_bfloat16* post_attn_norm = nullptr;
    hip_bfloat16* q_norm = nullptr;
    hip_bfloat16* k_norm = nullptr;
};

static int lt_gemm_bf16_nt(hipblasLtHandle_t lt, hipStream_t stream,
                           void* ws, size_t ws_bytes,
                           const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C,
                           int M, int N, int K) {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t layout_b = nullptr, layout_a = nullptr, layout_c = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    hipblasOperation_t trans_t = HIPBLAS_OP_T;
    hipblasOperation_t trans_n = HIPBLAS_OP_N;
    float alpha = 1.0f, beta = 0.0f;
    if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return -1;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));
    hipblasLtMatrixLayoutCreate(&layout_b, HIP_R_16BF, K, N, K);
    hipblasLtMatrixLayoutCreate(&layout_a, HIP_R_16BF, K, M, K);
    hipblasLtMatrixLayoutCreate(&layout_c, HIP_R_16BF, N, M, N);
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    hipblasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(lt, op, layout_b, layout_a, layout_c, layout_c, pref, 1, &heur, &returned);
    if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
        st = hipblasLtMatmul(lt, op, &alpha, B, layout_b, A, layout_a, &beta, C, layout_c, C, layout_c, &heur.algo, ws, ws_bytes, stream);
    } else {
        st = HIPBLAS_STATUS_NOT_SUPPORTED;
    }
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(layout_b);
    hipblasLtMatrixLayoutDestroy(layout_a);
    hipblasLtMatrixLayoutDestroy(layout_c);
    hipblasLtMatmulDescDestroy(op);
    return st == HIPBLAS_STATUS_SUCCESS ? 0 : -1;
}

}  // namespace

struct BackboneState {
    std::vector<void*> owned;
    bool is_u4 = false;
    BbLayer layers[kLayers];
    hip_bfloat16* final_norm = nullptr;
    float* lm_head = nullptr;           // [2052, 2048] F32
    hip_bfloat16* audio_embed = nullptr;  // [32816, 2048] BF16

    // KV Cache: [kLayers][2 * kMaxSeq * 8 * 128] BF16 (~234 MB total for B=2)
    hip_bfloat16* k_cache[kLayers]{};
    hip_bfloat16* v_cache[kLayers]{};

    // Decode buffers (fixed addresses for HIP Graph capture!)
    int32_t* d_pos = nullptr;           // [1]
    int32_t* d_frame = nullptr;         // [16]
    hip_bfloat16* d_h = nullptr;        // [2 * kMaxSeq, kHidden]
    hip_bfloat16* d_norm = nullptr;     // [2 * kMaxSeq, kHidden]
    hip_bfloat16* d_qkv = nullptr;      // [2 * kMaxSeq, kQKVDim]
    hip_bfloat16* d_q = nullptr;        // [2 * kMaxSeq, kQDim]
    hip_bfloat16* d_attn = nullptr;     // [2 * kMaxSeq, kQDim]
    hip_bfloat16* d_tmp = nullptr;      // [2 * kMaxSeq, kHidden]
    hip_bfloat16* d_ffn_gu = nullptr;   // [2 * kMaxSeq, 2 * kFfn]
    hip_bfloat16* d_ffn = nullptr;      // [2 * kMaxSeq, kFfn]
    hip_bfloat16* d_deq = nullptr;      // [2 * kFfn, kHidden] (~50.3 MB)
    float* d_logits = nullptr;          // [2, kLmVocab] F32
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;
    hipblasLtHandle_t lt = nullptr;

    // Captured decode HIP Graphs for B=1 and B=2
    hipGraphExec_t graph_b1 = nullptr;
    hipGraphExec_t graph_b2 = nullptr;
    hipStream_t capture_stream = nullptr;

    ~BackboneState() {
        if (graph_b1) hipGraphExecDestroy(graph_b1);
        if (graph_b2) hipGraphExecDestroy(graph_b2);
        if (capture_stream) hipStreamDestroy(capture_stream);
        if (lt) hipblasLtDestroy(lt);
        for (void* p : owned) hipFree(p);
    }

    bool load_linear(const HaloStFile& st, const std::string& base, int rows, int cols, BbLinear& out) {
        out.rows = rows;
        out.cols = cols;
        out.is_u4 = is_u4;
        if (is_u4) {
            out.qw4 = st.upload<uint8_t>(owned, base + ".qweight");
            out.scales4 = st.upload<__half>(owned, base + ".scales");
            out.mins4 = st.upload<__half>(owned, base + ".mins");
            return out.qw4 && out.scales4 && out.mins4;
        } else {
            out.w8 = st.upload<int8_t>(owned, base + ".weight");
            out.scale8 = st.upload<float>(owned, base + ".scale");
            return out.w8 && out.scale8;
        }
    }

    bool load(const char* safetensors_path) {
        HaloStFile st;
        if (!st.open_file(safetensors_path)) {
            std::fprintf(stderr, "[breeze-bb] failed to open %s\n", safetensors_path);
            return false;
        }
        is_u4 = (st.find("backbone_model.layers.0.self_attn.qkv_proj.qweight") != nullptr);
        for (int i = 0; i < kLayers; ++i) {
            const std::string p = "backbone_model.layers." + std::to_string(i);
            auto& L = layers[i];
            if (!load_linear(st, p + ".self_attn.qkv_proj", kQKVDim, kHidden, L.qkv) ||
                !load_linear(st, p + ".self_attn.o_proj", kHidden, kQDim, L.o_proj) ||
                !load_linear(st, p + ".mlp.gate_up_proj", 2 * kFfn, kHidden, L.gate_up) ||
                !load_linear(st, p + ".mlp.down_proj", kHidden, kFfn, L.down_proj)) {
                return false;
            }
            L.input_norm = st.upload<hip_bfloat16>(owned, p + ".input_layernorm.weight");
            L.post_attn_norm = st.upload<hip_bfloat16>(owned, p + ".post_attention_layernorm.weight");
            L.q_norm = st.upload<hip_bfloat16>(owned, p + ".self_attn.q_norm.weight");
            L.k_norm = st.upload<hip_bfloat16>(owned, p + ".self_attn.k_norm.weight");
            if (!L.input_norm || !L.post_attn_norm || !L.q_norm || !L.k_norm) return false;
        }
        final_norm = st.upload<hip_bfloat16>(owned, "backbone_model.norm.weight");
        lm_head = st.upload<float>(owned, "lm_head.weight");
        audio_embed = st.upload<hip_bfloat16>(owned, "audio_embed.weight");
        if (!final_norm || !lm_head || !audio_embed) return false;

        auto alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
            owned.push_back(p);
            return p;
        };
        const size_t kv_layer_bytes = static_cast<size_t>(2) * kMaxSeq * kKVHeads * kHeadDim * sizeof(hip_bfloat16);
        for (int i = 0; i < kLayers; ++i) {
            k_cache[i] = static_cast<hip_bfloat16*>(alloc(kv_layer_bytes));
            v_cache[i] = static_cast<hip_bfloat16*>(alloc(kv_layer_bytes));
            if (!k_cache[i] || !v_cache[i]) return false;
        }
        d_pos = static_cast<int32_t*>(alloc(sizeof(int32_t)));
        d_frame = static_cast<int32_t*>(alloc(kNumCodebooks * sizeof(int32_t)));
        // Prefill scratch up to S=1024, B=2
        constexpr int kPrefillMax = 1024;
        d_h = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kHidden * sizeof(hip_bfloat16)));
        d_norm = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kHidden * sizeof(hip_bfloat16)));
        d_qkv = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kQKVDim * sizeof(hip_bfloat16)));
        d_q = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kQDim * sizeof(hip_bfloat16)));
        d_attn = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kQDim * sizeof(hip_bfloat16)));
        d_tmp = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kHidden * sizeof(hip_bfloat16)));
        d_ffn_gu = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * 2 * kFfn * sizeof(hip_bfloat16)));
        d_ffn = static_cast<hip_bfloat16*>(alloc(2 * kPrefillMax * kFfn * sizeof(hip_bfloat16)));
        d_deq = static_cast<hip_bfloat16*>(alloc(static_cast<size_t>(2 * kFfn) * kHidden * sizeof(hip_bfloat16)));
        d_logits = static_cast<float*>(alloc(2 * kLmVocab * sizeof(float)));
        lt_ws = alloc(lt_ws_bytes);
        if (!d_pos || !d_h || !d_deq || !d_logits || !lt_ws) return false;
        if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS) return false;
        if (hipStreamCreateWithFlags(&capture_stream, hipStreamNonBlocking) != hipSuccess) return false;
        return true;
    }

    int run_linear_prefill(const BbLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int total_rows, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_dequant(lin.qw4, lin.scales4, lin.mins4, d_deq, lin.rows, lin.cols, stream);
        } else {
            halo_breeze_ops::launch_w8a16_dequant(lin.w8, lin.scale8, d_deq, static_cast<size_t>(lin.rows) * lin.cols, lin.cols, stream);
        }
        return lt_gemm_bf16_nt(lt, stream, lt_ws, lt_ws_bytes, x, d_deq, y, total_rows, lin.rows, lin.cols);
    }

    void run_linear_decode(const BbLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int batch, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_gemv(lin.qw4, lin.scales4, lin.mins4, x, y, lin.rows, lin.cols, batch, stream);
        } else {
            halo_breeze_ops::launch_w8a16_gemv(lin.w8, lin.scale8, x, y, lin.rows, lin.cols, batch, stream);
        }
    }

    void run_linear_decode_add(const BbLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int batch, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_gemv_add(lin.qw4, lin.scales4, lin.mins4, x, y, lin.rows, lin.cols, batch, stream);
        } else {
            halo_breeze_ops::launch_w8a16_gemv_add(lin.w8, lin.scale8, x, y, lin.rows, lin.cols, batch, stream);
        }
    }

    void run_gate_up_swiglu_decode(const BbLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int batch, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_gate_up_swiglu(lin.qw4, lin.scales4, lin.mins4, x, y, kFfn, lin.cols, batch, stream);
        } else {
            halo_breeze_ops::launch_w8a16_gate_up_swiglu(lin.w8, lin.scale8, x, y, kFfn, lin.cols, batch, stream);
        }
    }

    // Prefill [batch, seq_len, 2048] BF16 -> fills KV cache, writes last hidden to d_norm[0..batch*2048)
    // and logits to d_logits[0..batch*2052).
    int prefill(const hip_bfloat16* d_inputs_embeds, int seq_len, int batch, hipStream_t stream) {
        const int total_rows = batch * seq_len;
        HALO_HIP_CHECK(hipMemcpyAsync(d_h, d_inputs_embeds, static_cast<size_t>(total_rows) * kHidden * sizeof(hip_bfloat16),
                                      hipMemcpyDeviceToDevice, stream));
        for (int i = 0; i < kLayers; ++i) {
            const auto& L = layers[i];
            halo_breeze_ops::launch_rmsnorm(d_h, L.input_norm, d_norm, total_rows, kHidden, kRmsEps, stream);
            if (run_linear_prefill(L.qkv, d_norm, d_qkv, total_rows, stream) != 0) return -1;
            bb_prefill_qkv_rope_kernel<<<dim3(seq_len, kQHeads + 2 * kKVHeads, batch), dim3(kHeadDim), 0, stream>>>(
                d_qkv, L.q_norm, L.k_norm, d_q, k_cache[i], v_cache[i], seq_len, batch);
            bb_prefill_attn_kernel<<<dim3(seq_len, kQHeads, batch), dim3(kHeadDim), 0, stream>>>(
                d_q, k_cache[i], v_cache[i], d_attn, seq_len, batch);
            if (run_linear_prefill(L.o_proj, d_attn, d_tmp, total_rows, stream) != 0) return -1;
            halo_breeze_ops::launch_add_residual(d_h, d_tmp, static_cast<size_t>(total_rows) * kHidden, stream);

            halo_breeze_ops::launch_rmsnorm(d_h, L.post_attn_norm, d_norm, total_rows, kHidden, kRmsEps, stream);
            if (run_linear_prefill(L.gate_up, d_norm, d_ffn_gu, total_rows, stream) != 0) return -1;
            halo_breeze_ops::launch_swiglu(d_ffn_gu, d_ffn, total_rows, kFfn, stream);
            if (run_linear_prefill(L.down_proj, d_ffn, d_tmp, total_rows, stream) != 0) return -1;
            halo_breeze_ops::launch_add_residual(d_h, d_tmp, static_cast<size_t>(total_rows) * kHidden, stream);
        }
        // Extract last token per batch -> d_tmp[b, 2048], apply final RMSNorm -> d_norm[b, 2048]
        for (int b = 0; b < batch; ++b) {
            HALO_HIP_CHECK(hipMemcpyAsync(
                d_tmp + static_cast<size_t>(b) * kHidden,
                d_h + (static_cast<size_t>(b) * seq_len + (seq_len - 1)) * kHidden,
                kHidden * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        }
        halo_breeze_ops::launch_rmsnorm(d_tmp, final_norm, d_norm, batch, kHidden, kRmsEps, stream);
        halo_breeze_ops::launch_f32_head_gemv(lm_head, d_norm, d_logits, kLmVocab, kHidden, batch, stream);
        return 0;
    }

    void record_decode_body(int batch, hipStream_t stream) {
        bb_embed_frame_kernel<<<dim3((kHidden + 255) / 256), dim3(256), 0, stream>>>(
            audio_embed, d_frame, d_h, batch);
        for (int i = 0; i < kLayers; ++i) {
            const auto& L = layers[i];
            halo_breeze_ops::launch_rmsnorm(d_h, L.input_norm, d_norm, batch, kHidden, kRmsEps, stream);
            run_linear_decode(L.qkv, d_norm, d_qkv, batch, stream);
            bb_decode_qkv_rope_kernel<<<dim3(kQHeads + 2 * kKVHeads, batch), dim3(kHeadDim), 0, stream>>>(
                d_qkv, L.q_norm, L.k_norm, d_q, k_cache[i], v_cache[i], d_pos);
            bb_decode_attn_kernel<<<dim3(kQHeads, batch), dim3(256), 0, stream>>>(
                d_q, k_cache[i], v_cache[i], d_attn, d_pos);
            run_linear_decode_add(L.o_proj, d_attn, d_h, batch, stream);

            halo_breeze_ops::launch_rmsnorm(d_h, L.post_attn_norm, d_norm, batch, kHidden, kRmsEps, stream);
            run_gate_up_swiglu_decode(L.gate_up, d_norm, d_ffn, batch, stream);
            run_linear_decode_add(L.down_proj, d_ffn, d_h, batch, stream);
        }
        halo_breeze_ops::launch_rmsnorm(d_h, final_norm, d_norm, batch, kHidden, kRmsEps, stream);
        halo_breeze_ops::launch_f32_head_gemv(lm_head, d_norm, d_logits, kLmVocab, kHidden, batch, stream);
    }

    int ensure_graph(int batch) {
        hipGraphExec_t& target = (batch == 2) ? graph_b2 : graph_b1;
        if (target != nullptr) return 0;
        // 1 eager warmup + capture on private capture_stream
        int32_t zero = 0;
        HALO_HIP_CHECK(hipMemcpyAsync(d_pos, &zero, sizeof(int32_t), hipMemcpyHostToDevice, capture_stream));
        HALO_HIP_CHECK(hipMemsetAsync(d_frame, 0, kNumCodebooks * sizeof(int32_t), capture_stream));
        record_decode_body(batch, capture_stream);
        HALO_HIP_CHECK(hipStreamSynchronize(capture_stream));

        hipGraph_t g = nullptr;
        HALO_HIP_CHECK(hipStreamBeginCapture(capture_stream, hipStreamCaptureModeRelaxed));
        record_decode_body(batch, capture_stream);
        HALO_HIP_CHECK(hipStreamEndCapture(capture_stream, &g));
        HALO_HIP_CHECK(hipGraphInstantiate(&target, g, nullptr, nullptr, 0));
        hipGraphDestroy(g);
        return 0;
    }

    // Decode one frame at position `pos` (using HIP Graph). Outputs: d_norm[batch, 2048] & d_logits[batch, 2052].
    int decode_step(const int32_t* h_frame16, int pos, int batch, hipStream_t stream) {
        if (ensure_graph(batch) != 0) return -1;
        HALO_HIP_CHECK(hipMemcpyAsync(d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_frame, h_frame16, kNumCodebooks * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        hipGraphExec_t exec = (batch == 2) ? graph_b2 : graph_b1;
        HALO_HIP_CHECK(hipGraphLaunch(exec, stream));
        return 0;
    }
};

}  // namespace halo_breeze_bb
