// Parity & speed test for Breeze-TTS-2 MIOpen-free FP16 Audio Codec Decoder vs FP32 golden.
#include "codec_engine.hip"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    const char* codec_path = argc > 1 ? argv[1] : "/stage/models-hp/breeze_codec_fp16.safetensors";
    const char* golden_path = argc > 2 ? argv[2] : "/stage/golden/golden_codec.safetensors";

    HaloStFile gf;
    if (!gf.open_file(golden_path)) return 1;
    const auto* cm = gf.tensor("codes");
    const int T = static_cast<int>(cm->shape[1]);  // [1, T, 16]
    std::vector<int32_t> codes(static_cast<size_t>(T) * 16);
    std::vector<float> ref_pcm(static_cast<size_t>(T) * 1920);
    gf.copy_host("codes", codes.data(), codes.size() * sizeof(int32_t));
    gf.copy_host("pcm_f32", ref_pcm.data(), ref_pcm.size() * sizeof(float));

    halo_breeze_codec::CodecDecoderState codec;
    if (!codec.load(codec_path)) return 1;
    hipStream_t stream = nullptr;
    HALO_HIP_CHECK(hipStreamCreate(&stream));

    std::vector<float> got_pcm(ref_pcm.size());
    // Warmup
    if (codec.decode(codes.data(), T, got_pcm.data(), stream) != 0) return 1;
    HALO_HIP_CHECK(hipStreamSynchronize(stream));

    // Timed 5 runs
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 5; ++r) {
        if (codec.decode(codes.data(), T, got_pcm.data(), stream) != 0) return 1;
    }
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;

    double sig_pow = 0.0, err_pow = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref_pcm.size(); ++i) {
        double r = ref_pcm[i], g = got_pcm[i];
        double e = g - r;
        sig_pow += r * r;
        err_pow += e * e;
        dot += r * g;
        na += r * r;
        nb += g * g;
    }
    double snr_db = 10.0 * std::log10(sig_pow / (err_pow + 1e-18));
    double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf("test_codec: T=%d frames (%.2fs audio) | mean=%.2fms (%.2fms/frame) | SNR=%.2f dB | cos=%.6f\n",
                T, T * 0.08, ms, ms / T, snr_db, cos);
    hipStreamDestroy(stream);
    return (snr_db >= 40.0) ? 0 : 2;
}
