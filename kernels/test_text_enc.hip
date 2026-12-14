// Parity test for Breeze-TTS-2 T5Gemma2 Text Encoder against Phase 0 BF16 golden.
#include "text_encoder.hip"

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

int main(int argc, char** argv) {
    const char* te_path = argc > 1 ? argv[1] : "/stage/models-hp/breeze_te_w8a16.safetensors";
    const char* golden_path = argc > 2 ? argv[2] : "/stage/golden/golden_text_enc.safetensors";

    HaloStFile gf;
    if (!gf.open_file(golden_path)) {
        std::fprintf(stderr, "Failed to open golden %s\n", golden_path);
        return 1;
    }
    const auto* ids_m = gf.tensor("input_ids");
    const int seq_len = static_cast<int>(ids_m->shape[1]);
    std::vector<int32_t> ids(seq_len);
    std::vector<float> ref_emb(static_cast<size_t>(seq_len) * 2048);
    gf.copy_host("input_ids", ids.data(), ids.size() * sizeof(int32_t));
    gf.copy_host("inputs_embeds", ref_emb.data(), ref_emb.size() * sizeof(float));

    halo_breeze_te::TextEncoderState te;
    if (!te.load(te_path)) {
        std::fprintf(stderr, "Failed to load TE %s\n", te_path);
        return 1;
    }

    hipStream_t stream = nullptr;
    HALO_HIP_CHECK(hipStreamCreate(&stream));
    hip_bfloat16* d_out = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_out, ref_emb.size() * sizeof(hip_bfloat16)));

    // Warmup
    if (te.encode(ids.data(), seq_len, d_out, stream) != 0) return 1;
    HALO_HIP_CHECK(hipStreamSynchronize(stream));

    // Timed run
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 5; ++r) {
        if (te.encode(ids.data(), seq_len, d_out, stream) != 0) return 1;
    }
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;

    std::vector<hip_bfloat16> got_bf16(ref_emb.size());
    HALO_HIP_CHECK(hipMemcpy(got_bf16.data(), d_out, got_bf16.size() * sizeof(hip_bfloat16), hipMemcpyDeviceToHost));
    std::vector<float> got(ref_emb.size());
    for (size_t i = 0; i < got.size(); ++i) got[i] = static_cast<float>(got_bf16[i]);

    double cos = cosine_sim(got, ref_emb);
    std::printf("test_text_enc: S=%d, mean_ms=%.2f ms, cosine_sim=%.6f\n", seq_len, ms, cos);
    hipFree(d_out);
    hipStreamDestroy(stream);
    return (cos >= 0.998) ? 0 : 2;
}
