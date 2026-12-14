// Breeze-TTS-2 Depth Decoder (12L Llama-3, H=1024, FFN=8192, 8Q/2KV, D=128)
// for AMD Strix Halo (gfx1151).
//
// - Runs 15 sequential autoregressive steps per 80 ms audio frame (codebooks 1..15):
//   * Step 0: prefill 2 tokens [proj(backbone_hidden), proj(embed(cb0))] -> logits cb1
//   * Steps 1..14: decode 1 token [proj(embed(cb_k + k * 2051))] -> logits cb_{k+1}
// - Captures the ENTIRE 15-step autoregressive loop (including KV updates, FP32 codebooks_head,
//   CFG combine, and GPU sampling) into ONE hipGraphExec_t per batch size (B=1, B=2)!
// - Zero host-device synchronization during the 15 steps.

#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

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
void launch_quantize_bf16_to_i8(const hip_bfloat16* x, int8_t* x_q, float* x_scale,
                                int batch, int cols, hipStream_t stream);
void launch_rmsnorm_to_i8(const hip_bfloat16* x, const hip_bfloat16* weight,
                          int8_t* x_q, float* x_scale,
                          int batch, int cols, float eps, hipStream_t stream);
void launch_w8a8_sdot4_gemv(const int8_t* w, const float* w_scale,
                            const int8_t* x_q, const float* x_scale,
                            hip_bfloat16* y, int rows, int cols, int batch,
                            bool add_res, hipStream_t stream);
void launch_w8a8_sdot4_gate_up_swiglu(const int8_t* w_gu, const float* w_scale,
                                      const int8_t* x_q, const float* x_scale,
                                      hip_bfloat16* y, int ffn, int cols, int batch,
                                      hipStream_t stream);
void launch_f32_head_gemv(const float* w, const hip_bfloat16* x,
                          float* logits, int rows, int cols, int batch,
                          hipStream_t stream);
void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight,
                    hip_bfloat16* y, int rows, int cols, float eps, hipStream_t stream);
void launch_swiglu(const hip_bfloat16* gate_up, hip_bfloat16* y,
                   int rows, int width, hipStream_t stream);
void launch_add_residual(hip_bfloat16* dst, const hip_bfloat16* src,
                         size_t count, hipStream_t stream);
}  // namespace halo_breeze_ops

namespace halo_breeze_dd {
namespace {

constexpr int kLayers = 12;
constexpr int kHidden = 1024;
constexpr int kBackboneHidden = 2048;
constexpr int kFfn = 8192;
constexpr int kQHeads = 8;
constexpr int kKVHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;       // 1024
constexpr int kKVDim = kKVHeads * kHeadDim;     // 256
constexpr int kQKVDim = kQDim + 2 * kKVDim;     // 1536
constexpr int kVocab = 2051;
constexpr int kCodecVocab = 2048;
constexpr int kNumDecodeSteps = 15;
constexpr int kMaxSeq = 20;                     // max used = 17 (pos 0..16)
constexpr float kRmsEps = 1.0e-5f;              // depth_decoder_config.rms_norm_eps = 1e-5!
constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ float bf16f(hip_bfloat16 x) { return static_cast<float>(x); }

// Precompute Llama-3 scaled RoPE cos/sin table for positions [0..kMaxSeq) and pair [0..64).
// config: rope_theta=500000, factor=32.0, low_freq_factor=0.001953125, high_freq_factor=0.0078125,
//         original_max_position_embeddings=16
inline void build_llama3_rope_table(std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) {
    constexpr int half = kHeadDim / 2;
    constexpr double theta = 500000.0;
    constexpr double factor = 32.0;
    constexpr double low_f = 0.001953125;
    constexpr double high_f = 0.0078125;
    constexpr double old_ctx = 16.0;
    const double low_wavelen = old_ctx / low_f;
    const double high_wavelen = old_ctx / high_f;
    const double two_pi = 2.0 * 3.14159265358979323846;

    double inv_freq[half];
    for (int i = 0; i < half; ++i) {
        double base_inv = std::pow(theta, -static_cast<double>(2 * i) / static_cast<double>(kHeadDim));
        double wavelen = two_pi / base_inv;
        double adj = base_inv;
        if (wavelen > low_wavelen) {
            adj = base_inv / factor;
        } else if (wavelen >= high_wavelen) {
            double smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
            adj = (1.0 - smooth) * (base_inv / factor) + smooth * base_inv;
        }
        inv_freq[i] = adj;
    }
    cos_tbl.resize(kMaxSeq * half);
    sin_tbl.resize(kMaxSeq * half);
    for (int p = 0; p < kMaxSeq; ++p) {
        for (int i = 0; i < half; ++i) {
            double a = static_cast<double>(p) * inv_freq[i];
            cos_tbl[p * half + i] = static_cast<float>(std::cos(a));
            sin_tbl[p * half + i] = static_cast<float>(std::sin(a));
        }
    }
}

// Project a [batch, 2048] BF16 vector -> [batch, 1024] BF16 using inputs_embeds_projector [1024, 2048].
__global__ __launch_bounds__(128) void dd_proj_2048_to_1024_kernel(
    const hip_bfloat16* __restrict__ proj_w,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ y,
    int batch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    const int b = blockIdx.y;
    if (b >= batch) return;

    __shared__ uint4 s_x[kBackboneHidden / 8];
    const auto* xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * kBackboneHidden);
    for (int c = threadIdx.x; c < kBackboneHidden / 8; c += 128) s_x[c] = xv[c];
    __syncthreads();

    if (row >= kHidden) return;
    const auto* wv = reinterpret_cast<const uint4*>(proj_w + static_cast<size_t>(row) * kBackboneHidden);
    float acc = 0.0f;
    for (int c = lane; c < kBackboneHidden / 8; c += 32) {
        const uint4 w4 = wv[c];
        const uint4 x4 = s_x[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&w4);
        const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&x4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(bf16f(wp[i]), bf16f(xp[i]), acc);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (lane == 0) y[static_cast<size_t>(b) * kHidden + row] = hip_bfloat16(acc);
}

// Lookup token *d_tok (for codebook cb_offset) in shared audio_embed [32816, 2048],
// project 2048 -> 1024, and broadcast to [batch, 1024] BF16.
__global__ __launch_bounds__(128) void dd_embed_and_proj_kernel(
    const hip_bfloat16* __restrict__ audio_embed,
    const hip_bfloat16* __restrict__ proj_w,
    const int32_t* __restrict__ d_tok,
    int cb_idx,
    hip_bfloat16* __restrict__ y,
    int batch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    const int tok = *d_tok;
    const size_t emb_row = static_cast<size_t>(cb_idx) * kVocab + tok;
    __shared__ uint4 s_x[kBackboneHidden / 8];
    const auto* xv = reinterpret_cast<const uint4*>(audio_embed + emb_row * kBackboneHidden);
    for (int c = threadIdx.x; c < kBackboneHidden / 8; c += 128) s_x[c] = xv[c];
    __syncthreads();

    if (row >= kHidden) return;
    const auto* wv = reinterpret_cast<const uint4*>(proj_w + static_cast<size_t>(row) * kBackboneHidden);
    float acc = 0.0f;
    for (int c = lane; c < kBackboneHidden / 8; c += 32) {
        const uint4 w4 = wv[c];
        const uint4 x4 = s_x[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&w4);
        const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&x4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(bf16f(wp[i]), bf16f(xp[i]), acc);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (lane == 0) {
        const hip_bfloat16 v = hip_bfloat16(acc);
        for (int b = 0; b < batch; ++b) {
            y[static_cast<size_t>(b) * kHidden + row] = v;
        }
    }
}

// Depth decoder QKV split + RoPE + KV cache store at fixed compile-time `pos` (0..16).
// Grid: (12, batch), Block: 128 threads. (0..7=Q, 8..9=K, 10..11=V)
__global__ void dd_qkv_rope_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_cache,
    hip_bfloat16* __restrict__ v_cache,
    int pos) {
    const int head_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int c = threadIdx.x;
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

    constexpr int half = kHeadDim / 2;
    const int pair = (c < half) ? c : (c - half);
    const float cs = cos_tbl[pos * half + pair];
    const float sn = sin_tbl[pos * half + pair];
    const float a = bf16f(src[pair]);
    const float b_val = bf16f(src[pair + half]);
    const float rot = (c < half) ? (a * cs - b_val * sn) : (b_val * cs + a * sn);

    if (is_q) {
        q_out[(static_cast<size_t>(b) * kQHeads + h) * kHeadDim + c] = hip_bfloat16(rot);
    } else {
        k_cache[((static_cast<size_t>(b) * kMaxSeq + pos) * kKVHeads + h) * kHeadDim + c] = hip_bfloat16(rot);
    }
}

// Fast warp-level depth decoder GQA attention (8Q/2KV, D=128) over [0..pos] (max pos = 16).
// 1 wave32 per head (32 lanes x 4 elements = 128), zero __syncthreads() barriers!
// Grid: (kQHeads, batch), Block: 32 threads.
__global__ void dd_attn_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ out,
    int pos) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31
    const int kvh = h >> 2;        // 8Q / 2KV = 4 groups

    const hip_bfloat16* q_ptr = q + (static_cast<size_t>(b) * kQHeads + h) * kHeadDim;
    const float q0 = bf16f(q_ptr[lane * 4 + 0]);
    const float q1 = bf16f(q_ptr[lane * 4 + 1]);
    const float q2 = bf16f(q_ptr[lane * 4 + 2]);
    const float q3 = bf16f(q_ptr[lane * 4 + 3]);

    float m_prev = -INFINITY, l_prev = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t base_b = static_cast<size_t>(b) * kMaxSeq;
    for (int ki = 0; ki <= pos; ++ki) {
        const size_t kv = ((base_b + ki) * kKVHeads + kvh) * kHeadDim + lane * 4;
        float dot = q0 * bf16f(k_cache[kv + 0])
                  + q1 * bf16f(k_cache[kv + 1])
                  + q2 * bf16f(k_cache[kv + 2])
                  + q3 * bf16f(k_cache[kv + 3]);
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
        const float score = dot * kAttnScale;
        const float m_new = fmaxf(m_prev, score);
        const float alpha = expf(m_prev - m_new);
        const float p = expf(score - m_new);
        l_prev = l_prev * alpha + p;
        a0 = a0 * alpha + p * bf16f(v_cache[kv + 0]);
        a1 = a1 * alpha + p * bf16f(v_cache[kv + 1]);
        a2 = a2 * alpha + p * bf16f(v_cache[kv + 2]);
        a3 = a3 * alpha + p * bf16f(v_cache[kv + 3]);
        m_prev = m_new;
    }
    const float inv_l = 1.0f / fmaxf(l_prev, 1e-12f);
    hip_bfloat16* o_ptr = out + (static_cast<size_t>(b) * kQHeads + h) * kHeadDim;
    o_ptr[lane * 4 + 0] = hip_bfloat16(a0 * inv_l);
    o_ptr[lane * 4 + 1] = hip_bfloat16(a1 * inv_l);
    o_ptr[lane * 4 + 2] = hip_bfloat16(a2 * inv_l);
    o_ptr[lane * 4 + 3] = hip_bfloat16(a3 * inv_l);
}

// GPU CFG combine + greedy or top-k/temperature sampling for one depth step (graph-safe!).
// Reads raw logits [batch, 2051], optionally copies combined logits to d_debug_logits[step],
// writes sampled token (0..2047) into d_out_tokens[step] and *d_cur_tok.
__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast parallel GPU CFG combine + greedy / top-k sampling (256 threads cooperatively!).
// Eliminates the serial 1-thread 2048*50 insertion-sort bottleneck.
__global__ void dd_cfg_sample_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ d_cfg_scale,
    const float* __restrict__ d_temp,
    const int32_t* __restrict__ d_top_k,
    const uint64_t* __restrict__ d_seed,
    int step,
    int batch,
    int32_t* __restrict__ d_out_tokens,
    int32_t* __restrict__ d_cur_tok,
    float* __restrict__ d_debug_logits) {
    __shared__ float s_logits[kCodecVocab];
    __shared__ float s_max_val[8];
    __shared__ int s_max_idx[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float cfg = *d_cfg_scale;
    const float temp = *d_temp;
    const int top_k = *d_top_k;

    float local_max = -INFINITY;
    int local_idx = 0;
    for (int i = tid; i < kCodecVocab; i += 256) {
        float v = logits[i];
        if (batch == 2) {
            const float u = logits[kVocab + i];
            v = u + cfg * (v - u);
        }
        s_logits[i] = v;
        if (d_debug_logits != nullptr) {
            d_debug_logits[static_cast<size_t>(step) * kVocab + i] = v;
        }
        if (v > local_max) { local_max = v; local_idx = i; }
    }
    if (d_debug_logits != nullptr && tid < (kVocab - kCodecVocab)) {
        const int idx = kCodecVocab + tid;
        float v = logits[idx];
        if (batch == 2) v = logits[kVocab + idx] + cfg * (v - logits[kVocab + idx]);
        d_debug_logits[static_cast<size_t>(step) * kVocab + idx] = v;
    }

    // Parallel warp max reduction
    for (int d = 16; d; d >>= 1) {
        const float ov = __shfl_xor(local_max, d, 32);
        const int oi = __shfl_xor(local_idx, d, 32);
        if (ov > local_max) { local_max = ov; local_idx = oi; }
    }
    if (lane == 0) { s_max_val[warp] = local_max; s_max_idx[warp] = local_idx; }
    __syncthreads();

    if (tid == 0) {
        float gmax = s_max_val[0];
        int gidx = s_max_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max_val[w] > gmax) { gmax = s_max_val[w]; gidx = s_max_idx[w]; }
        }
        s_max_val[0] = gmax;
        s_max_idx[0] = gidx;
    }
    __syncthreads();

    // Fast greedy path
    if (temp <= 1e-6f || top_k == 1) {
        if (tid == 0) {
            d_out_tokens[step] = s_max_idx[0];
            *d_cur_tok = s_max_idx[0];
        }
        return;
    }

    // Parallel Gumbel-Max top-k sampling:
    // Find approximate top-k threshold via parallel softmax + Gumbel noise over all 2048 entries
    // or parallel radix/top-k. For top_k=50, computing exact top-50 via 8-thread-per-lane or
    // Gumbel-Max over entries within top-k:
    // Actually, iterative parallel argmax for k=50 takes 50 * 0.5us = 25us? Even faster:
    // Each of 256 threads holds 8 values -> find threshold via 10 steps of parallel binary search!
    const float gmax = s_max_val[0];
    const int k = (top_k > 0 && top_k < kCodecVocab) ? top_k : 50;
    __shared__ int s_cnt[8];
    float lo = gmax - 30.0f, hi = gmax;
    for (int it = 0; it < 12; ++it) {
        const float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int i = tid; i < kCodecVocab; i += 256) {
            if (s_logits[i] >= mid) ++cnt;
        }
        for (int d = 16; d; d >>= 1) cnt += __shfl_xor(cnt, d, 32);
        if (lane == 0) s_cnt[warp] = cnt;
        __syncthreads();
        int total = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] + s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
        if (total > k) lo = mid; else hi = mid;
        __syncthreads();
    }
    const float thresh = lo;

    // Parallel Gumbel-Max over all tokens >= thresh: mathematically IDENTICAL to categorical softmax sampling!
    const uint64_t base_seed = *d_seed ^ (static_cast<uint64_t>(step + 1) * 0x517cc1b727220a95ULL);
    float best_g = -INFINITY;
    int best_i = s_max_idx[0];
    const float inv_t = 1.0f / temp;
    for (int i = tid; i < kCodecVocab; i += 256) {
        const float v = s_logits[i];
        if (v >= thresh) {
            const uint64_t r = splitmix64(base_seed ^ static_cast<uint64_t>(i));
            const float u = fmaxf(static_cast<float>(r >> 40) * (1.0f / 16777216.0f), 1e-7f);
            const float gumbel = -logf(-logf(u));
            const float score = (v - gmax) * inv_t + gumbel;
            if (score > best_g) { best_g = score; best_i = i; }
        }
    }
    for (int d = 16; d; d >>= 1) {
        const float ov = __shfl_xor(best_g, d, 32);
        const int oi = __shfl_xor(best_i, d, 32);
        if (ov > best_g) { best_g = ov; best_i = oi; }
    }
    if (lane == 0) { s_max_val[warp] = best_g; s_max_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float fg = s_max_val[0];
        int fi = s_max_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max_val[w] > fg) { fg = s_max_val[w]; fi = s_max_idx[w]; }
        }
        d_out_tokens[step] = fi;
        *d_cur_tok = fi;
    }
}

struct DdLinear {
    int rows = 0, cols = 0;
    bool is_u4 = false;
    int8_t* w8 = nullptr;
    float* scale8 = nullptr;
    uint8_t* qw4 = nullptr;
    __half* scales4 = nullptr;
    __half* mins4 = nullptr;
};

struct DdLayer {
    DdLinear qkv, o_proj, gate_up, down_proj;
    hip_bfloat16* input_norm = nullptr;
    hip_bfloat16* post_attn_norm = nullptr;
};

}  // namespace

struct DepthDecoderState {
    std::vector<void*> owned;
    bool is_u4 = false;
    DdLayer layers[kLayers];
    hip_bfloat16* final_norm = nullptr;
    hip_bfloat16* inputs_embeds_proj = nullptr;  // [1024, 2048] BF16
    float* codebooks_head = nullptr;             // [15, 2051, 1024] F32
    const hip_bfloat16* audio_embed_ref = nullptr;  // Borrowed from BackboneState [32816, 2048] BF16
    float* d_cos = nullptr;
    float* d_sin = nullptr;

    // Static KV cache: [kLayers][2 * kMaxSeq * 2 * 128] BF16 (~250 KB total!)
    hip_bfloat16* k_cache[kLayers]{};
    hip_bfloat16* v_cache[kLayers]{};

    // Graph I/O buffers
    hip_bfloat16* d_bb_hidden = nullptr;   // [2, 2048]
    int32_t* d_cur_tok = nullptr;          // [1]
    int32_t* d_out_tokens = nullptr;       // [15]
    float* d_cfg_scale = nullptr;          // [1]
    float* d_temp = nullptr;               // [1]
    int32_t* d_top_k = nullptr;            // [1]
    uint64_t* d_seed = nullptr;            // [1]
    float* d_debug_logits = nullptr;       // [15, 2051] (optional for parity test)

    // Layer scratch
    hip_bfloat16* d_h = nullptr;           // [2, 1024]
    hip_bfloat16* d_norm = nullptr;        // [2, 1024]
    hip_bfloat16* d_qkv = nullptr;         // [2, 1536]
    hip_bfloat16* d_q = nullptr;           // [2, 1024]
    hip_bfloat16* d_attn = nullptr;        // [2, 1024]
    hip_bfloat16* d_tmp = nullptr;         // [2, 1024]
    hip_bfloat16* d_ffn_gu = nullptr;      // [2, 16384]
    hip_bfloat16* d_ffn = nullptr;         // [2, 8192]
    int8_t* d_xq = nullptr;                // [2, 8192] int8 activation scratch for sdot4
    float* d_xscale = nullptr;             // [2] activation scale
    float* d_logits = nullptr;             // [2, 2051]

    hipGraphExec_t graph_b1 = nullptr;
    hipGraphExec_t graph_b2 = nullptr;
    hipStream_t capture_stream = nullptr;
    bool record_debug_logits = false;

    ~DepthDecoderState() {
        if (graph_b1) hipGraphExecDestroy(graph_b1);
        if (graph_b2) hipGraphExecDestroy(graph_b2);
        if (capture_stream) hipStreamDestroy(capture_stream);
        for (void* p : owned) hipFree(p);
    }

    bool load_linear(const HaloStFile& st, const std::string& base, int rows, int cols, DdLinear& out) {
        out.rows = rows;
        out.cols = cols;
        // Detect per-tensor quantization! Supports pure W8A16, pure U4A16, or Hybrid (W8A16 attn + U4A16 MLP).
        out.is_u4 = (st.find(base + ".qweight") != nullptr);
        if (out.is_u4) {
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

    bool load(const char* safetensors_path, const hip_bfloat16* shared_audio_embed) {
        audio_embed_ref = shared_audio_embed;
        HaloStFile st;
        if (!st.open_file(safetensors_path)) {
            std::fprintf(stderr, "[breeze-dd] failed to open %s\n", safetensors_path);
            return false;
        }
        is_u4 = (st.find("depth_decoder.model.layers.0.mlp.gate_up_proj.qweight") != nullptr);
        for (int i = 0; i < kLayers; ++i) {
            const std::string p = "depth_decoder.model.layers." + std::to_string(i);
            auto& L = layers[i];
            if (!load_linear(st, p + ".self_attn.qkv_proj", kQKVDim, kHidden, L.qkv) ||
                !load_linear(st, p + ".self_attn.o_proj", kHidden, kQDim, L.o_proj) ||
                !load_linear(st, p + ".mlp.gate_up_proj", 2 * kFfn, kHidden, L.gate_up) ||
                !load_linear(st, p + ".mlp.down_proj", kHidden, kFfn, L.down_proj)) {
                return false;
            }
            L.input_norm = st.upload<hip_bfloat16>(owned, p + ".input_layernorm.weight");
            L.post_attn_norm = st.upload<hip_bfloat16>(owned, p + ".post_attention_layernorm.weight");
            if (!L.input_norm || !L.post_attn_norm) return false;
        }
        final_norm = st.upload<hip_bfloat16>(owned, "depth_decoder.model.norm.weight");
        inputs_embeds_proj = st.upload<hip_bfloat16>(owned, "depth_decoder.model.inputs_embeds_projector.weight");
        codebooks_head = st.upload<float>(owned, "depth_decoder.codebooks_head.weight");
        if (!final_norm || !inputs_embeds_proj || !codebooks_head) return false;

        auto alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
            owned.push_back(p);
            return p;
        };
        std::vector<float> h_cos, h_sin;
        build_llama3_rope_table(h_cos, h_sin);
        d_cos = static_cast<float*>(alloc(h_cos.size() * sizeof(float)));
        d_sin = static_cast<float*>(alloc(h_sin.size() * sizeof(float)));
        HALO_HIP_CHECK(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * sizeof(float), hipMemcpyHostToDevice));
        HALO_HIP_CHECK(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(float), hipMemcpyHostToDevice));

        const size_t kv_bytes = static_cast<size_t>(2) * kMaxSeq * kKVHeads * kHeadDim * sizeof(hip_bfloat16);
        for (int i = 0; i < kLayers; ++i) {
            k_cache[i] = static_cast<hip_bfloat16*>(alloc(kv_bytes));
            v_cache[i] = static_cast<hip_bfloat16*>(alloc(kv_bytes));
            if (!k_cache[i] || !v_cache[i]) return false;
        }
        d_bb_hidden = static_cast<hip_bfloat16*>(alloc(2 * kBackboneHidden * sizeof(hip_bfloat16)));
        d_cur_tok = static_cast<int32_t*>(alloc(sizeof(int32_t)));
        d_out_tokens = static_cast<int32_t*>(alloc(kNumDecodeSteps * sizeof(int32_t)));
        d_cfg_scale = static_cast<float*>(alloc(sizeof(float)));
        d_temp = static_cast<float*>(alloc(sizeof(float)));
        d_top_k = static_cast<int32_t*>(alloc(sizeof(int32_t)));
        d_seed = static_cast<uint64_t*>(alloc(sizeof(uint64_t)));
        d_debug_logits = static_cast<float*>(alloc(kNumDecodeSteps * kVocab * sizeof(float)));

        d_h = static_cast<hip_bfloat16*>(alloc(2 * kHidden * sizeof(hip_bfloat16)));
        d_norm = static_cast<hip_bfloat16*>(alloc(2 * kHidden * sizeof(hip_bfloat16)));
        d_qkv = static_cast<hip_bfloat16*>(alloc(2 * kQKVDim * sizeof(hip_bfloat16)));
        d_q = static_cast<hip_bfloat16*>(alloc(2 * kQDim * sizeof(hip_bfloat16)));
        d_attn = static_cast<hip_bfloat16*>(alloc(2 * kQDim * sizeof(hip_bfloat16)));
        d_tmp = static_cast<hip_bfloat16*>(alloc(2 * kHidden * sizeof(hip_bfloat16)));
        d_ffn_gu = static_cast<hip_bfloat16*>(alloc(2 * 2 * kFfn * sizeof(hip_bfloat16)));
        d_ffn = static_cast<hip_bfloat16*>(alloc(2 * kFfn * sizeof(hip_bfloat16)));
        d_xq = static_cast<int8_t*>(alloc(2 * kFfn * sizeof(int8_t)));
        d_xscale = static_cast<float*>(alloc(2 * sizeof(float)));
        d_logits = static_cast<float*>(alloc(2 * kVocab * sizeof(float)));
        if (!d_bb_hidden || !d_h || !d_logits) return false;
        if (hipStreamCreateWithFlags(&capture_stream, hipStreamNonBlocking) != hipSuccess) return false;
        return true;
    }

    void run_linear(const DdLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int batch, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_gemv(lin.qw4, lin.scales4, lin.mins4, x, y, lin.rows, lin.cols, batch, stream);
        } else {
            halo_breeze_ops::launch_w8a16_gemv(lin.w8, lin.scale8, x, y, lin.rows, lin.cols, batch, stream);
        }
    }

    void run_linear_add(const DdLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int batch, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_gemv_add(lin.qw4, lin.scales4, lin.mins4, x, y, lin.rows, lin.cols, batch, stream);
        } else {
            halo_breeze_ops::launch_w8a16_gemv_add(lin.w8, lin.scale8, x, y, lin.rows, lin.cols, batch, stream);
        }
    }

    void run_gate_up_swiglu(const DdLinear& lin, const hip_bfloat16* x, hip_bfloat16* y, int batch, hipStream_t stream) {
        if (lin.is_u4) {
            halo_breeze_ops::launch_u4a16_g32_gate_up_swiglu(lin.qw4, lin.scales4, lin.mins4, x, y, kFfn, lin.cols, batch, stream);
        } else {
            halo_breeze_ops::launch_w8a16_gate_up_swiglu(lin.w8, lin.scale8, x, y, kFfn, lin.cols, batch, stream);
        }
    }

    void run_transformer_step(int pos, int batch, hipStream_t stream) {
        for (int i = 0; i < kLayers; ++i) {
            const auto& L = layers[i];
            halo_breeze_ops::launch_rmsnorm(d_h, L.input_norm, d_norm, batch, kHidden, kRmsEps, stream);
            run_linear(L.qkv, d_norm, d_qkv, batch, stream);
            dd_qkv_rope_kernel<<<dim3(kQHeads + 2 * kKVHeads, batch), dim3(kHeadDim), 0, stream>>>(
                d_qkv, d_cos, d_sin, d_q, k_cache[i], v_cache[i], pos);
            dd_attn_kernel<<<dim3(kQHeads, batch), dim3(32), 0, stream>>>(
                d_q, k_cache[i], v_cache[i], d_attn, pos);
            run_linear_add(L.o_proj, d_attn, d_h, batch, stream);

            halo_breeze_ops::launch_rmsnorm(d_h, L.post_attn_norm, d_norm, batch, kHidden, kRmsEps, stream);
            run_gate_up_swiglu(L.gate_up, d_norm, d_ffn, batch, stream);
            run_linear_add(L.down_proj, d_ffn, d_h, batch, stream);
        }
    }

    // Capture the ENTIRE 15-step autoregressive depth loop into `stream` (for single HIP Graph capture!).
    void record_full_15step_loop(int batch, hipStream_t stream) {
        // Position 0: backbone_last_hidden_state -> project 2048 -> 1024 -> populate KV[0]
        dd_proj_2048_to_1024_kernel<<<dim3((kHidden + 3) / 4, batch), dim3(128), 0, stream>>>(
            inputs_embeds_proj, d_bb_hidden, d_h, batch);
        run_transformer_step(0, batch, stream);

        // Steps 0..14 (positions 1..15, predicting codebooks 1..15)
        for (int step = 0; step < kNumDecodeSteps; ++step) {
            dd_embed_and_proj_kernel<<<dim3((kHidden + 3) / 4), dim3(128), 0, stream>>>(
                audio_embed_ref, inputs_embeds_proj, d_cur_tok, step, d_h, batch);
            run_transformer_step(step + 1, batch, stream);
            halo_breeze_ops::launch_rmsnorm(d_h, final_norm, d_norm, batch, kHidden, kRmsEps, stream);
            const float* head_w = codebooks_head + static_cast<size_t>(step) * kVocab * kHidden;
            halo_breeze_ops::launch_f32_head_gemv(head_w, d_norm, d_logits, kVocab, kHidden, batch, stream);
            dd_cfg_sample_kernel<<<dim3(1), dim3(256), 0, stream>>>(
                d_logits, d_cfg_scale, d_temp, d_top_k, d_seed, step, batch,
                d_out_tokens, d_cur_tok, record_debug_logits ? d_debug_logits : nullptr);
        }
    }

    int ensure_graph(int batch) {
        hipGraphExec_t& target = (batch == 2) ? graph_b2 : graph_b1;
        if (target != nullptr) return 0;
        float one = 1.0f, zero = 0.0f;
        int32_t k1 = 1, tok0 = 0;
        uint64_t seed0 = 42;
        HALO_HIP_CHECK(hipMemcpyAsync(d_cfg_scale, &one, sizeof(float), hipMemcpyHostToDevice, capture_stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_temp, &zero, sizeof(float), hipMemcpyHostToDevice, capture_stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_top_k, &k1, sizeof(int32_t), hipMemcpyHostToDevice, capture_stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_cur_tok, &tok0, sizeof(int32_t), hipMemcpyHostToDevice, capture_stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_seed, &seed0, sizeof(uint64_t), hipMemcpyHostToDevice, capture_stream));
        HALO_HIP_CHECK(hipMemsetAsync(d_bb_hidden, 0, 2 * kBackboneHidden * sizeof(hip_bfloat16), capture_stream));
        record_full_15step_loop(batch, capture_stream);
        HALO_HIP_CHECK(hipStreamSynchronize(capture_stream));

        hipGraph_t g = nullptr;
        HALO_HIP_CHECK(hipStreamBeginCapture(capture_stream, hipStreamCaptureModeRelaxed));
        record_full_15step_loop(batch, capture_stream);
        HALO_HIP_CHECK(hipStreamEndCapture(capture_stream, &g));
        HALO_HIP_CHECK(hipGraphInstantiate(&target, g, nullptr, nullptr, 0));
        hipGraphDestroy(g);
        return 0;
    }

    // Run full 15-step depth decode via single HIP Graph replay.
    int run_15steps(const hip_bfloat16* d_backbone_hidden_src, int32_t cb0_token,
                    float cfg_scale, float temperature, int32_t top_k, uint64_t seed,
                    int batch, int32_t* h_out15, hipStream_t stream) {
        if (ensure_graph(batch) != 0) return -1;
        HALO_HIP_CHECK(hipMemcpyAsync(d_bb_hidden, d_backbone_hidden_src,
                                      static_cast<size_t>(batch) * kBackboneHidden * sizeof(hip_bfloat16),
                                      hipMemcpyDeviceToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_cur_tok, &cb0_token, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_cfg_scale, &cfg_scale, sizeof(float), hipMemcpyHostToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_temp, &temperature, sizeof(float), hipMemcpyHostToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_top_k, &top_k, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_seed, &seed, sizeof(uint64_t), hipMemcpyHostToDevice, stream));

        hipGraphExec_t exec = (batch == 2) ? graph_b2 : graph_b1;
        HALO_HIP_CHECK(hipGraphLaunch(exec, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(h_out15, d_out_tokens, kNumDecodeSteps * sizeof(int32_t),
                                      hipMemcpyDeviceToHost, stream));
        return 0;
    }
};

}  // namespace halo_breeze_dd
