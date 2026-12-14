#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloBreezeEngine HaloBreezeEngine;

typedef struct HaloBreezeMetrics {
    double text_enc_ms;
    double prefill_ms;
    double backbone_ms;
    double depth_ms;
    double codec_ms;
    double ttfa_ms;
    double total_ms;
    int32_t num_frames;
    int32_t sample_rate;
} HaloBreezeMetrics;

// Streaming chunk callback: called with 24 kHz mono s16le PCM samples.
// Return 0 to continue, non-zero to abort generation early.
typedef int (*HaloBreezeChunkCb)(const int16_t* pcm, int32_t num_samples,
                                 int32_t is_final, void* user_data);

HaloBreezeEngine* halo_breeze_load(const char* model_dir);
void halo_breeze_free(HaloBreezeEngine* engine);
const char* halo_breeze_profile(const HaloBreezeEngine* engine);

// Generate speech from pre-tokenized prompt segments and optional reference 16-RVQ codes.
// ref_codes: optional [ref_frames * 16] int16 array (NULL if no reference audio).
// cfg_scale: 1.0 disables CFG; >1.0 runs B=2 CFG with neg_* inputs.
int halo_breeze_generate(
    HaloBreezeEngine* engine,
    const int32_t* pos_text_ids,
    const int32_t* pos_text_seg_lens,
    int32_t pos_num_text_segs,
    const int32_t* neg_text_ids,
    const int32_t* neg_text_seg_lens,
    int32_t neg_num_text_segs,
    const int16_t* ref_codes,
    int32_t ref_frames,
    float cfg_scale,
    float temperature,
    int32_t top_k,
    float top_p,
    float repetition_penalty,
    uint64_t seed,
    int32_t max_new_tokens,
    int32_t chunk_frames,
    HaloBreezeChunkCb chunk_cb,
    void* user_data,
    HaloBreezeMetrics* out_metrics);

// Encode 24 kHz mono f32 reference audio to 16-codebook RVQ frames (for inline cloning).
// Returns number of frames written to out_codes (capacity max_frames * 16), or <0 on error.
int halo_breeze_encode_ref_audio(
    HaloBreezeEngine* engine,
    const float* pcm_24k,
    int32_t num_samples,
    int16_t* out_codes,
    int32_t max_frames);

#ifdef __cplusplus
}
#endif
