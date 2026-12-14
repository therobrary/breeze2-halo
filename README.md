# breeze2-halo

A fast, standalone **HIP + Rust** inference engine for **Breeze-TTS-2** (`BreezeBlue/Breeze-TTS-2`, 3.47B) on AMD **Strix Halo** (`gfx1151`, Radeon 8060S) with zero Python, PyTorch, or MIOpen at runtime.

- **Custom HIP kernel library (`kernels/libhalo_breeze.a`):**
  - `T5Gemma2` 26-layer text encoder (`W8A16`, CPU-resident `262K` embed table saving `~604 MB` GPU GTT)
  - `Qwen3` 28-layer semantic backbone (`W8A16` / `U4A16 g=32`, fused `Gate+Up+SwiGLU`, fused `GEMV+ResidualAdd`, Split-K GQA, `B=1` & CFG-fused `B=2` HIP Graph decode)
  - `BreezeDepthDecoder` 12-layer Llama-3 depth decoder (**single-graph 15-step unrolled HIP Graph**, hybrid `W8A16` attention + MSE-calibrated `U4A16 g=32` MLP)
  - `Qwen3TTSTokenizerV2` MIOpen-free stateful `24 kHz` vocoder (`FP16` convs + `FP32` SnakeBeta/norms, `54.3 dB` SNR, `0.75 ms/frame`)
- **Single-binary Rust `axum` server (`server/`):** Full `audio-breeze-tts` compatibility API (`/v1/audio/speech`, `/v1/audio/voices`, `/v1/models`, `/health/live`, `/health/ready`, bearer auth, 9 migrated `.voice.json` profiles) plus low-latency `24 kHz s16le` PCM streaming (`/v1/audio/speech/stream`) and `--cli` offline mode.
- **Container image:** `breeze2-halo:gfx1151` (`1.02 GB`, `FROM rocm102-min:gfx1151`, non-root `3000:3000`, read-only rootfs compatible).

## Published Hugging Face Weights

| Profile | Hugging Face Repo | Precision |
|---|---|---|
| **High-Precision (`breeze2-hp`)** | [`robrary/breeze-tts-2-w8a16-halo`](https://huggingface.co/robrary/breeze-tts-2-w8a16-halo) | `W8A16` TE + `W8A16` Backbone + `W8A16` Depth Decoder + `FP16` Vocoder (`15/15` exact depth match, `54.3 dB` codec SNR) |
| **Max-Speed (`breeze2-ms`)** | [`robrary/breeze-tts-2-u4a16-halo`](https://huggingface.co/robrary/breeze-tts-2-u4a16-halo) | `W8A16` TE + `U4A16 g=32` Backbone + Hybrid Depth Decoder (`W8A16` attn + MSE `U4A16 g=32` MLP) + `FP16` Vocoder |

## Benchmarks (`library` — Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`, ROCm 10.2.0)

| Prompt | `audiocpp` Q8_0 (baseline) | `breeze2-hp` (`W8A16`) | **`breeze2-ms` (Hybrid `U4A16`)** | Gain vs. `audiocpp` |
|---|---:|---:|---:|---:|
| `short_saved_voice` (`Robert`, ~6 s) | `4.93 s` (`1.07×`, RTF `0.934`) | `3.98 s` (`1.47×`, RTF `0.682`) | **`3.58 s`** (**`1.92×`**, RTF `0.520`) | **`1.79×`** |
| `design_cfg` (`breeze-design`, CFG, ~10 s) | `9.47 s` (`1.20×`, RTF `0.834`) | `6.74 s` (`1.66×`, RTF `0.602`) | **`4.34 s`** (**`2.04×`**, RTF `0.489`) | **`1.70×`** |
| `long_saved_voice` (`Robert`, ~58 s) | `51.30 s` (`1.14×`, RTF `0.877`) | `32.07 s` (`1.57×`, RTF `0.636`) | **`27.11 s`** (**`2.08×`**, RTF `0.481`) | **`1.82×`** |
| **HTTP PCM Streaming TTFA** | *(not supported)* | `407 ms` | **`338 ms`** | Native `24 kHz s16le` |
| **GPU GTT / Containers** | `4.19 GiB` / `2` containers | `4.26 GiB` / `1` container | **`3.64 GiB` / `1` container** | **`-560 MiB` GTT** |

## Quick Start

```bash
# 1. Download Max-Speed weights
hf download robrary/breeze-tts-2-u4a16-halo --local-dir ./models

# 2. Build & run (requires /dev/kfd, /dev/dri, and rocm102-min:gfx1151)
docker build -t breeze2-halo:gfx1151 .
docker run -d --name breeze2-halo --restart unless-stopped \
  --device=/dev/kfd --device=/dev/dri/renderD128 \
  -p 8231:8000 -v $(pwd)/models:/models:ro -v $(pwd)/voices:/voices:ro \
  breeze2-halo:gfx1151
```

## Layout

- `kernels/` — `libhalo_breeze.a` HIP kernels (`breeze_ops.hip`, `text_encoder.hip`, `backbone_engine.hip`, `depth_engine.hip`, `codec_engine.hip`, `breeze_engine.hip`) + per-stage golden parity tests.
- `quantize/` — offline safetensors exporter (`export_breeze.py` for `hp` W8A16 and `ms` Hybrid U4A16 profiles).
- `server/` — Rust `axum` HTTP/streaming server and CLI (`main.rs`, `ffi.rs`, `voices.rs`).
- `bench/` — baseline timings, golden fixture generator, and end-to-end benchmark JSONs.

## Licensing

Original code, HIP kernels, and quantization tooling in this repository are licensed under Apache-2.0. Upstream `BreezeBlue/Breeze-TTS-2` weights and derived outputs are governed by the BreezeBlue Research and Non-Commercial License (personal/non-commercial use only).
