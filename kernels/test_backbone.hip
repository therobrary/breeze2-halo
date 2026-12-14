// Parity & speed test for Breeze-TTS-2 Qwen3 Backbone (HP W8A16 and MS U4A16) vs BF16 golden.
#include "backbone_engine.hip"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static int argmax_2048(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < 2048; ++i) if (v[i] > v[best]) best = i;
    return best;
}

int main(int argc, char** argv) {
    const char* bb_path = argc > 1 ? argv[1] : "/stage/models-hp/breeze_bb_w8a16.safetensors";
    const char* golden_path = argc > 2 ? argv[2] : "/stage/golden/golden_backbone.safetensors";

    HaloStFile gf;
    if (!gf.open_file(golden_path)) return 1;
    const int seq_len = static_cast<int>(gf.tensor("prefill_embeds")->shape[1]);
    std::vector<float> prefill_f32(static_cast<size_t>(seq_len) * 2048);
    std::vector<float> ref_plogits(2052), ref_slogits(2052);
    std::vector<int32_t> frame0(16);
    gf.copy_host("prefill_embeds", prefill_f32.data(), prefill_f32.size() * sizeof(float));
    gf.copy_host("prefill_logits", ref_plogits.data(), ref_plogits.size() * sizeof(float));
    gf.copy_host("step0_logits", ref_slogits.data(), ref_slogits.size() * sizeof(float));
    gf.copy_host("frame0", frame0.data(), frame0.size() * sizeof(int32_t));

    std::vector<hip_bfloat16> prefill_bf16(prefill_f32.size());
    for (size_t i = 0; i < prefill_f32.size(); ++i) prefill_bf16[i] = hip_bfloat16(prefill_f32[i]);

    halo_breeze_bb::BackboneState bb;
    if (!bb.load(bb_path)) return 1;
    hipStream_t stream = nullptr;
    HALO_HIP_CHECK(hipStreamCreate(&stream));

    hip_bfloat16* d_in = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_in, prefill_bf16.size() * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMemcpy(d_in, prefill_bf16.data(), prefill_bf16.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));

    // Pre-capture B=1 and B=2 graphs before prefill
    bb.ensure_graph(1);
    bb.ensure_graph(2);

    auto t0 = std::chrono::steady_clock::now();
    if (bb.prefill(d_in, seq_len, 1, stream) != 0) return 1;
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> got_plogits(2052);
    HALO_HIP_CHECK(hipMemcpy(got_plogits.data(), bb.d_logits, 2052 * sizeof(float), hipMemcpyDeviceToHost));

    // Step 0 decode
    if (bb.decode_step(frame0.data(), seq_len, 1, stream) != 0) return 1;
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> got_slogits(2052);
    HALO_HIP_CHECK(hipMemcpy(got_slogits.data(), bb.d_logits, 2052 * sizeof(float), hipMemcpyDeviceToHost));

    // Benchmark 50 B=1 and 50 B=2 HIP-Graph decode steps
    auto td1 = std::chrono::steady_clock::now();
    for (int s = 0; s < 50; ++s) bb.decode_step(frame0.data(), seq_len + s, 1, stream);
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double b1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td1).count() / 50.0;

    auto td2 = std::chrono::steady_clock::now();
    for (int s = 0; s < 50; ++s) bb.decode_step(frame0.data(), seq_len + s, 2, stream);
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double b2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td2).count() / 50.0;

    double p_cos = cosine_sim(got_plogits, ref_plogits);
    double s_cos = cosine_sim(got_slogits, ref_slogits);
    std::printf("test_backbone (%s): prefill=%.2fms cos=%.6f argmax=%d(ref=%d) | step0 cos=%.6f argmax=%d(ref=%d) | decode B=1 %.2fms, B=2(CFG) %.2fms\n",
                bb.is_u4 ? "U4A16" : "W8A16",
                prefill_ms, p_cos, argmax_2048(got_plogits), argmax_2048(ref_plogits),
                s_cos, argmax_2048(got_slogits), argmax_2048(ref_slogits),
                b1_ms, b2_ms);

    hipFree(d_in);
    hipStreamDestroy(stream);
    return (p_cos >= 0.990 && s_cos >= 0.990) ? 0 : 2;
}
