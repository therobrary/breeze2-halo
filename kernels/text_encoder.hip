// Breeze-TTS-2 T5Gemma2 Text Encoder (26L, H=1152, FFN=6912, 4Q/1KV, D=256)
// + linear projection (1152 -> 2048) for AMD Strix Halo (gfx1151).
//
// - Keeps 262,158 x 1152 embed_tokens in CPU memory (saves ~604 MB GPU GTT!)
// - W8A16 weights dequantized on-the-fly into a single reusable BF16 scratch buffer
//   for hipBLASLt BF16 GEMMs (zero extra weight VRAM, fast for sequence lengths 16..512).
// - Bidirectional self-attention with sliding window (512) on 5/6 layers and full on
//   layers 5, 11, 17, 23 (linear RoPE factor=8.0, theta=1e6; sliding theta=1e4).
// - Centered RMSNorm (+1.0) already pre-baked into exported BF16 norm weights.

#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace halo_breeze_ops {
void launch_w8a16_dequant(const int8_t* w, const float* scale, hip_bfloat16* out,
                          size_t count, int cols, hipStream_t stream);
void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight,
                    hip_bfloat16* y, int rows, int cols, float eps, hipStream_t stream);
void launch_geglu_tanh(const hip_bfloat16* gate_up, hip_bfloat16* y,
                       int rows, int width, hipStream_t stream);
void launch_add_residual(hip_bfloat16* dst, const hip_bfloat16* src,
                         size_t count, hipStream_t stream);
}  // namespace halo_breeze_ops

namespace halo_breeze_te {
namespace {

constexpr int kLayers = 26;
constexpr int kHidden = 1152;
constexpr int kFfn = 6912;
constexpr int kQHeads = 4;
constexpr int kKVHeads = 1;
constexpr int kHeadDim = 256;
constexpr int kQDim = kQHeads * kHeadDim;       // 1024
constexpr int kKVDim = kKVHeads * kHeadDim;     // 256
constexpr int kQKVDim = kQDim + 2 * kKVDim;     // 1536
constexpr int kOutDim = 2048;
constexpr int kVocab = 262158;
constexpr int kMaxSeq = 1024;
constexpr int kSlidingWindow = 512;
constexpr float kRmsEps = 1.0e-6f;
constexpr float kAttnScale = 1.0f / 16.0f;      // query_pre_attn_scalar = 256 -> 1/sqrt(256)
constexpr float kEmbedScale = 33.94112549695428f;  // sqrt(1152)

inline bool is_full_attn_layer(int l) {
    return l == 5 || l == 11 || l == 17 || l == 23;
}

__device__ __forceinline__ float bf16f(hip_bfloat16 x) { return static_cast<float>(x); }

// Split fused QKV [S, 1536] -> Q [S, 4, 256], K [S, 1, 256], V [S, 1, 256],
// apply per-head QK-RMSNorm (pre-baked +1 weights) and RoPE.
__global__ void te_qkv_norm_rope_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_out,
    hip_bfloat16* __restrict__ v_out,
    int seq_len, float rope_theta, float rope_factor) {
    const int s = blockIdx.x;
    const int head_idx = blockIdx.y;  // 0..3 = Q, 4 = K, 5 = V
    const int c = threadIdx.x;        // 0..255
    if (s >= seq_len || c >= kHeadDim) return;

    const hip_bfloat16* row = qkv + static_cast<size_t>(s) * kQKVDim;
    if (head_idx == 5) {
        v_out[static_cast<size_t>(s) * kHeadDim + c] = row[kQDim + kKVDim + c];
        return;
    }

    const hip_bfloat16* src = (head_idx < kQHeads)
        ? (row + head_idx * kHeadDim)
        : (row + kQDim);
    const hip_bfloat16* nw = (head_idx < kQHeads) ? q_norm_w : k_norm_w;

    __shared__ float vals[kHeadDim];
    __shared__ float red[kHeadDim];
    const float v = bf16f(src[c]);
    vals[c] = v;
    red[c] = v * v;
    __syncthreads();
    for (int stride = kHeadDim / 2; stride; stride >>= 1) {
        if (c < stride) red[c] += red[c + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(kHeadDim) + kRmsEps);
    vals[c] = (v * inv) * bf16f(nw[c]);
    __syncthreads();

    // RoPE (rotate_half: pair (c, c + 128))
    const int half = kHeadDim / 2;
    const int pair = (c < half) ? c : (c - half);
    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * pair) / static_cast<float>(kHeadDim)) / rope_factor;
    const float angle = static_cast<float>(s) * inv_freq;
    const float cs = cosf(angle);
    const float sn = sinf(angle);
    const float a = vals[pair];
    const float b = vals[pair + half];
    const float rotated = (c < half) ? (a * cs - b * sn) : (b * cs + a * sn);

    if (head_idx < kQHeads) {
        q_out[(static_cast<size_t>(s) * kQHeads + head_idx) * kHeadDim + c] = hip_bfloat16(rotated);
    } else {
        k_out[static_cast<size_t>(s) * kHeadDim + c] = hip_bfloat16(rotated);
    }
}

// Bidirectional GQA attention (4Q/1KV, D=256) with optional sliding window.
// Grid: (seq_len, kQHeads), Block: 256 threads (1 thread per head_dim element).
__global__ void te_bidir_attn_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k,
    const hip_bfloat16* __restrict__ v,
    hip_bfloat16* __restrict__ out,
    int seq_len, int window) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (qi >= seq_len || h >= kQHeads || d >= kHeadDim) return;

    const float qv = bf16f(q[(static_cast<size_t>(qi) * kQHeads + h) * kHeadDim + d]);
    const int k_start = (window > 0 && qi - window + 1 > 0) ? (qi - window + 1) : 0;
    const int k_end = (window > 0 && qi + window < seq_len) ? (qi + window) : seq_len;

    __shared__ float s_dot[kHeadDim];
    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    float acc = 0.0f;

    for (int ki = k_start; ki < k_end; ++ki) {
        const float kv = bf16f(k[static_cast<size_t>(ki) * kHeadDim + d]);
        s_dot[d] = qv * kv;
        __syncthreads();
        for (int stride = kHeadDim / 2; stride; stride >>= 1) {
            if (d < stride) s_dot[d] += s_dot[d + stride];
            __syncthreads();
        }
        const float score = s_dot[0] * kAttnScale;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float p = expf(score - m_new);
        l_prev = l_prev * alpha + p;
        const float vv = bf16f(v[static_cast<size_t>(ki) * kHeadDim + d]);
        acc = acc * alpha + p * vv;
        m_prev = m_new;
        __syncthreads();
    }

    out[(static_cast<size_t>(qi) * kQHeads + h) * kHeadDim + d] = hip_bfloat16(acc / fmaxf(l_prev, 1e-12f));
}

struct TeW8Linear {
    int8_t* w = nullptr;
    float* scale = nullptr;
    int rows = 0;
    int cols = 0;
};

struct TeLayer {
    TeW8Linear qkv, o_proj, gate_up, down_proj;
    hip_bfloat16* pre_attn_norm = nullptr;
    hip_bfloat16* post_attn_norm = nullptr;
    hip_bfloat16* pre_ffn_norm = nullptr;
    hip_bfloat16* post_ffn_norm = nullptr;
    hip_bfloat16* q_norm = nullptr;
    hip_bfloat16* k_norm = nullptr;
};

static int lt_gemm_bf16_nt(hipblasLtHandle_t lt, hipStream_t stream,
                           void* ws, size_t ws_bytes,
                           const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C,
                           int M, int N, int K) {
    // Row-major C[M, N] = A[M, K] * B[N, K]^T
    // Col-major C^T[N, M] = B^T[K, N]^T * A^T[K, M]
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

struct TextEncoderState {
    HaloStFile embed_st;
    const uint16_t* embed_mmap = nullptr;  // [262158, 1152] BF16 demand-paged via mmap
    std::vector<void*> owned;
    TeLayer layers[kLayers];
    hip_bfloat16* final_norm = nullptr;
    TeW8Linear proj;

    // Reusable device scratch
    hip_bfloat16* d_h = nullptr;        // [kMaxSeq, kHidden]
    hip_bfloat16* d_norm = nullptr;     // [kMaxSeq, kHidden]
    hip_bfloat16* d_qkv = nullptr;      // [kMaxSeq, kQKVDim]
    hip_bfloat16* d_q = nullptr;        // [kMaxSeq, kQDim]
    hip_bfloat16* d_k = nullptr;        // [kMaxSeq, kKVDim]
    hip_bfloat16* d_v = nullptr;        // [kMaxSeq, kKVDim]
    hip_bfloat16* d_attn = nullptr;     // [kMaxSeq, kQDim]
    hip_bfloat16* d_tmp = nullptr;      // [kMaxSeq, kHidden]
    hip_bfloat16* d_ffn_gu = nullptr;   // [kMaxSeq, 2 * kFfn]
    hip_bfloat16* d_ffn = nullptr;      // [kMaxSeq, kFfn]
    hip_bfloat16* d_deq = nullptr;      // [2 * kFfn, kHidden] (~31.8 MB reusable dequant buffer)
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;
    hipblasLtHandle_t lt = nullptr;

    ~TextEncoderState() {
        if (lt) hipblasLtDestroy(lt);
        for (void* p : owned) hipFree(p);
    }

    bool load_linear(const HaloStFile& st, const std::string& base, int rows, int cols, TeW8Linear& out) {
        out.rows = rows;
        out.cols = cols;
        out.w = st.upload<int8_t>(owned, base + ".weight");
        out.scale = st.upload<float>(owned, base + ".scale");
        return out.w != nullptr && out.scale != nullptr;
    }

    bool load(const char* safetensors_path) {
        if (!embed_st.open_file(safetensors_path)) {
            std::fprintf(stderr, "[breeze-te] failed to open %s\n", safetensors_path);
            return false;
        }
        HaloStFile& st = embed_st;
        // Demand-page embed_tokens directly from mmap (zero eager copy into RAM!)
        const auto* emb_meta = st.find("text_encoder.embed_tokens.weight");
        const size_t emb_bytes = static_cast<size_t>(kVocab) * kHidden * sizeof(uint16_t);
        if (!emb_meta || emb_meta->off1 - emb_meta->off0 != emb_bytes) {
            std::fprintf(stderr, "[breeze-te] missing or wrong-size text_encoder.embed_tokens.weight\n");
            return false;
        }
        embed_mmap = reinterpret_cast<const uint16_t*>(st.data_base + emb_meta->off0);
        // Advise kernel to only fault in pages we actually touch (no sequential readahead on 604 MB table)
        madvise(st.mapped, st.file_sz, MADV_RANDOM);
        for (int i = 0; i < kLayers; ++i) {
            const std::string p = "text_encoder.layers." + std::to_string(i);
            auto& L = layers[i];
            if (!load_linear(st, p + ".self_attn.qkv_proj", kQKVDim, kHidden, L.qkv) ||
                !load_linear(st, p + ".self_attn.o_proj", kHidden, kQDim, L.o_proj) ||
                !load_linear(st, p + ".mlp.gate_up_proj", 2 * kFfn, kHidden, L.gate_up) ||
                !load_linear(st, p + ".mlp.down_proj", kHidden, kFfn, L.down_proj)) {
                std::fprintf(stderr, "[breeze-te] missing linear in layer %d\n", i);
                return false;
            }
            L.pre_attn_norm = st.upload<hip_bfloat16>(owned, p + ".pre_self_attn_layernorm.weight");
            L.post_attn_norm = st.upload<hip_bfloat16>(owned, p + ".post_self_attn_layernorm.weight");
            L.pre_ffn_norm = st.upload<hip_bfloat16>(owned, p + ".pre_feedforward_layernorm.weight");
            L.post_ffn_norm = st.upload<hip_bfloat16>(owned, p + ".post_feedforward_layernorm.weight");
            L.q_norm = st.upload<hip_bfloat16>(owned, p + ".self_attn.q_norm.weight");
            L.k_norm = st.upload<hip_bfloat16>(owned, p + ".self_attn.k_norm.weight");
            if (!L.pre_attn_norm || !L.post_attn_norm || !L.pre_ffn_norm || !L.post_ffn_norm || !L.q_norm || !L.k_norm)
                return false;
        }
        final_norm = st.upload<hip_bfloat16>(owned, "text_encoder.norm.weight");
        if (!final_norm || !load_linear(st, "text_encoder_proj", kOutDim, kHidden, proj)) return false;

        auto alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
            owned.push_back(p);
            return p;
        };
        d_h = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kHidden * sizeof(hip_bfloat16)));
        d_norm = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kHidden * sizeof(hip_bfloat16)));
        d_qkv = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kQKVDim * sizeof(hip_bfloat16)));
        d_q = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kQDim * sizeof(hip_bfloat16)));
        d_k = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kKVDim * sizeof(hip_bfloat16)));
        d_v = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kKVDim * sizeof(hip_bfloat16)));
        d_attn = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kQDim * sizeof(hip_bfloat16)));
        d_tmp = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kHidden * sizeof(hip_bfloat16)));
        d_ffn_gu = static_cast<hip_bfloat16*>(alloc(kMaxSeq * 2 * kFfn * sizeof(hip_bfloat16)));
        d_ffn = static_cast<hip_bfloat16*>(alloc(kMaxSeq * kFfn * sizeof(hip_bfloat16)));
        d_deq = static_cast<hip_bfloat16*>(alloc(static_cast<size_t>(2 * kFfn) * kHidden * sizeof(hip_bfloat16)));
        lt_ws = alloc(lt_ws_bytes);
        if (!d_h || !d_deq || !lt_ws) return false;
        if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS) return false;
        return true;
    }

    int run_linear(const TeW8Linear& lin, const hip_bfloat16* x, hip_bfloat16* y, int seq_len, hipStream_t stream) {
        halo_breeze_ops::launch_w8a16_dequant(
            lin.w, lin.scale, d_deq, static_cast<size_t>(lin.rows) * lin.cols, lin.cols, stream);
        return lt_gemm_bf16_nt(lt, stream, lt_ws, lt_ws_bytes, x, d_deq, y, seq_len, lin.rows, lin.cols);
    }

    // Encode token_ids[0..seq_len) -> d_out_proj [seq_len, 2048] BF16 on GPU.
    int encode(const int32_t* token_ids, int seq_len, hip_bfloat16* d_out_proj, hipStream_t stream) {
        if (seq_len <= 0 || seq_len > kMaxSeq) return -1;
        // Gather scaled embeddings on CPU and upload once
        std::vector<hip_bfloat16> h_emb(static_cast<size_t>(seq_len) * kHidden);
        for (int s = 0; s < seq_len; ++s) {
            int tid = token_ids[s];
            if (tid < 0 || tid >= kVocab) tid = 0;
            const uint16_t* src = embed_mmap + static_cast<size_t>(tid) * kHidden;
            hip_bfloat16* dst = h_emb.data() + static_cast<size_t>(s) * kHidden;
            for (int c = 0; c < kHidden; ++c) {
                hip_bfloat16 raw;
                std::memcpy(&raw, &src[c], sizeof(uint16_t));
                dst[c] = hip_bfloat16(static_cast<float>(raw) * kEmbedScale);
            }
        }
        HALO_HIP_CHECK(hipMemcpyAsync(d_h, h_emb.data(), h_emb.size() * sizeof(hip_bfloat16),
                                      hipMemcpyHostToDevice, stream));

        for (int i = 0; i < kLayers; ++i) {
            const auto& L = layers[i];
            const bool full = is_full_attn_layer(i);
            const float theta = full ? 1000000.0f : 10000.0f;
            const float factor = full ? 8.0f : 1.0f;
            const int win = full ? 0 : kSlidingWindow;

            halo_breeze_ops::launch_rmsnorm(d_h, L.pre_attn_norm, d_norm, seq_len, kHidden, kRmsEps, stream);
            if (run_linear(L.qkv, d_norm, d_qkv, seq_len, stream) != 0) return -1;
            te_qkv_norm_rope_kernel<<<dim3(seq_len, 6), dim3(kHeadDim), 0, stream>>>(
                d_qkv, L.q_norm, L.k_norm, d_q, d_k, d_v, seq_len, theta, factor);
            te_bidir_attn_kernel<<<dim3(seq_len, kQHeads), dim3(kHeadDim), 0, stream>>>(
                d_q, d_k, d_v, d_attn, seq_len, win);
            if (run_linear(L.o_proj, d_attn, d_tmp, seq_len, stream) != 0) return -1;
            halo_breeze_ops::launch_rmsnorm(d_tmp, L.post_attn_norm, d_tmp, seq_len, kHidden, kRmsEps, stream);
            halo_breeze_ops::launch_add_residual(d_h, d_tmp, static_cast<size_t>(seq_len) * kHidden, stream);

            halo_breeze_ops::launch_rmsnorm(d_h, L.pre_ffn_norm, d_norm, seq_len, kHidden, kRmsEps, stream);
            if (run_linear(L.gate_up, d_norm, d_ffn_gu, seq_len, stream) != 0) return -1;
            halo_breeze_ops::launch_geglu_tanh(d_ffn_gu, d_ffn, seq_len, kFfn, stream);
            if (run_linear(L.down_proj, d_ffn, d_tmp, seq_len, stream) != 0) return -1;
            halo_breeze_ops::launch_rmsnorm(d_tmp, L.post_ffn_norm, d_tmp, seq_len, kHidden, kRmsEps, stream);
            halo_breeze_ops::launch_add_residual(d_h, d_tmp, static_cast<size_t>(seq_len) * kHidden, stream);
        }

        halo_breeze_ops::launch_rmsnorm(d_h, final_norm, d_norm, seq_len, kHidden, kRmsEps, stream);
        if (run_linear(proj, d_norm, d_out_proj, seq_len, stream) != 0) return -1;
        return 0;
    }
};

}  // namespace halo_breeze_te
