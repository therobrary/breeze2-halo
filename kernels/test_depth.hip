// Parity & speed test for Breeze-TTS-2 15-step Unrolled HIP-Graph Depth Decoder.
#include "depth_engine.hip"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

int main(int argc, char** argv) {
    const char* dd_path = argc > 1 ? argv[1] : "/stage/models-hp/breeze_dd_w8a16.safetensors";
    const char* bb_path = argc > 2 ? argv[2] : "/stage/models-hp/breeze_bb_w8a16.safetensors";
    const char* golden_path = argc > 3 ? argv[3] : "/stage/golden/golden_depth.safetensors";

    HaloStFile bb_st;
    if (!bb_st.open_file(bb_path)) return 1;
    std::vector<void*> tmp_owned;
    hip_bfloat16* d_audio_embed = bb_st.upload<hip_bfloat16>(tmp_owned, "audio_embed.weight");
    if (!d_audio_embed) return 1;

    HaloStFile gf;
    if (!gf.open_file(golden_path)) return 1;
    std::vector<float> h_bb(2048), ref_logits(15 * 2051);
    int32_t cb0 = 0;
    std::vector<int32_t> ref_toks(15);
    gf.copy_host("backbone_hidden", h_bb.data(), h_bb.size() * sizeof(float));
    gf.copy_host("cb0_token", &cb0, sizeof(int32_t));
    gf.copy_host("depth_logits", ref_logits.data(), ref_logits.size() * sizeof(float));
    gf.copy_host("depth_tokens", ref_toks.data(), ref_toks.size() * sizeof(int32_t));

    std::vector<hip_bfloat16> h_bb_bf16(2 * 2048);
    for (int i = 0; i < 2048; ++i) {
        h_bb_bf16[i] = hip_bfloat16(h_bb[i]);
        h_bb_bf16[2048 + i] = hip_bfloat16(h_bb[i]);
    }
    hip_bfloat16* d_bb_in = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_bb_in, h_bb_bf16.size() * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMemcpy(d_bb_in, h_bb_bf16.data(), h_bb_bf16.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));

    halo_breeze_dd::DepthDecoderState dd;
    dd.record_debug_logits = true;
    if (!dd.load(dd_path, d_audio_embed)) return 1;
    dd.ensure_graph(1);
    dd.ensure_graph(2);

    hipStream_t stream = nullptr;
    HALO_HIP_CHECK(hipStreamCreate(&stream));

    int32_t got_toks[15]{};
    dd.run_15steps(d_bb_in, cb0, 1.0f, 0.0f, 1, 42, 1, got_toks, stream);
    HALO_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> got_logits(15 * 2051);
    HALO_HIP_CHECK(hipMemcpy(got_logits.data(), dd.d_debug_logits, got_logits.size() * sizeof(float), hipMemcpyDeviceToHost));

    int exact_matches = 0;
    double min_cos = 1.0, sum_cos = 0.0;
    for (int s = 0; s < 15; ++s) {
        double c = cosine_sim(&got_logits[s * 2051], &ref_logits[s * 2051], 2051);
        min_cos = std::min(min_cos, c);
        sum_cos += c;
        if (got_toks[s] == ref_toks[s]) exact_matches++;
        std::printf("  cb%02d: got=%4d ref=%4d cos=%.6f%s\n", s + 1, got_toks[s], ref_toks[s], c,
                    (got_toks[s] == ref_toks[s]) ? "" : "  <-- DIFF");
    }

    // Benchmark 30 frames (B=1 and B=2 CFG) + profile 1 single step breakdown
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < 30; ++r) {
        dd.run_15steps(d_bb_in, cb0, 1.0f, 0.9f, 50, 42 + r, 1, got_toks, stream);
    }
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double b1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 30.0;

    // Profile eager 16-step transformer time
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, stream);
    for (int r = 0; r < 16; ++r) dd.run_transformer_step(r, 1, stream);
    hipEventRecord(e1, stream);
    hipEventSynchronize(e1);
    float eager_16_ms = 0.0f;
    hipEventElapsedTime(&eager_16_ms, e0, e1);
    hipEventDestroy(e0); hipEventDestroy(e1);

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < 30; ++r) {
        dd.run_15steps(d_bb_in, cb0, 3.0f, 0.9f, 50, 42 + r, 2, got_toks, stream);
    }
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double b2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() / 30.0;

    std::printf("test_depth (%s): exact=%d/15 mean_cos=%.6f min_cos=%.6f | 15-step graph B=1 %.2fms, B=2(CFG) %.2fms | eager 16-step %.2fms\n",
                dd.is_u4 ? "U4A16" : "W8A16", exact_matches, sum_cos / 15.0, min_cos, b1_ms, b2_ms, eager_16_ms);

    hipFree(d_bb_in);
    for (void* p : tmp_owned) hipFree(p);
    hipStreamDestroy(stream);
    return (sum_cos / 15.0 >= 0.98) ? 0 : 2;
}
