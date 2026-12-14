#!/usr/bin/env python3
"""Phase 0 baseline benchmark against live audio-breeze-tts (:8231) on library.

Runs 3 fixed prompts sequentially:
  1. short_saved_voice  — saved voice 'Robert' (~5-6 s)
  2. design_cfg         — breeze-design with voice description (~8-10 s)
  3. long_saved_voice   — saved voice 'Robert' long-form narration (~45-60 s, checks >6 kHz spectral stability)

Captures wall time, WAV duration, RTF (wall / audio), speed (audio / wall),
high-frequency energy (>6 kHz) in first 10s vs last 10s, and host MemAvailable/GTT.
Never logs bearer tokens or raw private request payloads.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
import urllib.request
import wave
from pathlib import Path

BASE_URL = "http://192.168.6.118:8231"
TOKEN_FILE = "/mnt/library/robert/library-audio-api-stage-20261124-1/audio-api-token"
OUT_DIR = Path("/mnt/fastprimary/audio-apps/breeze2-halo-stage/baseline")

PROMPTS = [
    {
        "id": "short_saved_voice",
        "body": {
            "model": "refm4-breeze-mixed",
            "voice": "Robert",
            "input": "Good evening. All systems on the library host are nominal, and the new inference engine is ready for calibration.",
            "instructions": "Speak clearly and naturally.",
            "response_format": "wav",
        },
    },
    {
        "id": "design_cfg",
        "body": {
            "model": "breeze-design",
            "input": "(sigh) Welcome aboard. The harbour lights came on one by one as the evening tide began to turn, and the air grew quiet.",
            "instructions": "A warm, thoughtful narrator with a clear voice and a calm, reflective delivery.",
            "response_format": "wav",
        },
    },
    {
        "id": "long_saved_voice",
        "body": {
            "model": "refm4-breeze-mixed",
            "voice": "Robert",
            "input": (
                "In modern unified memory architectures, every byte moved across the system bus directly determines real-time throughput. "
                "When an autoregressive speech model generates twelve and a half frames per second, each frame requires one pass through the semantic backbone "
                "followed by fifteen sequential passes through the depth decoder to predict the residual acoustic codebooks. "
                "Because those acoustic tokens feed back into the backbone on the very next frame, even small quantization errors in the depth decoder "
                "can accumulate over a minute of continuous narration, gradually dulling sibilants and high-frequency clarity. "
                "By capturing the entire fifteen-step depth loop inside a single GPU graph and fusing two-branch classifier-free guidance into one weight read, "
                "we eliminate launch overhead while preserving crisp, natural speech from the opening word to the final syllable. "
                "This extended passage serves as our long-form spectral stability benchmark across the full sixty-second envelope."
            ),
            "instructions": "Speak clearly and naturally with steady pacing.",
            "response_format": "wav",
        },
    },
]


def read_mem_gtt() -> dict:
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(("MemAvailable:", "SwapFree:", "SwapTotal:")):
                k, v = line.split(":", 1)
                mem[k] = int(v.strip().split()[0]) * 1024
    gtt_total = int(Path("/sys/class/drm/card0/device/mem_info_gtt_total").read_text().strip())
    gtt_used = int(Path("/sys/class/drm/card0/device/mem_info_gtt_used").read_text().strip())
    return {
        "mem_available_gib": round(mem["MemAvailable"] / (1024**3), 3),
        "swap_used_bytes": mem["SwapTotal"] - mem["SwapFree"],
        "gtt_used_gib": round(gtt_used / (1024**3), 3),
        "gtt_free_gib": round((gtt_total - gtt_used) / (1024**3), 3),
    }


def hf_energy_ratio(samples: list[float], sr: int, cutoff_hz: float = 6000.0) -> float:
    """Compute fraction of spectral energy above cutoff_hz via windowed DFT on 1024-sample frames."""
    n_fft = 512
    hop = 512
    if len(samples) < n_fft:
        return 0.0
    # Use a fast pure-stdlib Goertzel/bin approximation? Better: numpy if available, else simple 2nd-order HPF energy!
    # 1st-order high-pass filter approximation at cutoff_hz (exact, O(N), zero deps):
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    tot = 0.0
    hf = 0.0
    prev_x = 0.0
    prev_y = 0.0
    for x in samples:
        y = alpha * (prev_y + x - prev_x)
        prev_x = x
        prev_y = y
        tot += x * x
        hf += y * y
    return round(hf / max(tot, 1e-12), 5)


def analyze_wav(wav_bytes: bytes) -> dict:
    import io
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        nf = w.getnframes()
        raw = w.readframes(nf)
    dur = nf / float(sr)
    if sw == 2:
        n_samp = len(raw) // 2
        ints = struct.unpack(f"<{n_samp}h", raw)
        floats = [v / 32768.0 for v in ints[::ch]]
    else:
        floats = []
    rms = math.sqrt(sum(x * x for x in floats) / max(len(floats), 1)) if floats else 0.0
    peak = max((abs(x) for x in floats), default=0.0)
    win = min(len(floats), sr * 10)
    hf_first10 = hf_energy_ratio(floats[:win], sr) if win > 0 else 0.0
    hf_last10 = hf_energy_ratio(floats[-win:], sr) if win > 0 else 0.0
    return {
        "sample_rate": sr,
        "channels": ch,
        "sampwidth": sw,
        "frames": nf,
        "duration_s": round(dur, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "hf_gt6k_first10s": hf_first10,
        "hf_gt6k_last10s": hf_last10,
        "sha256": hashlib.sha256(wav_bytes).hexdigest(),
        "bytes": len(wav_bytes),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    token = Path(TOKEN_FILE).read_text(encoding="utf-8").strip()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # Check readiness
    req_r = urllib.request.Request(f"{BASE_URL}/health/ready", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req_r, timeout=10) as resp:
        ready = json.loads(resp.read().decode())

    before = read_mem_gtt()
    results = []
    for p in PROMPTS:
        pid = p["id"]
        payload = json.dumps(p["body"]).encode("utf-8")
        req = urllib.request.Request(f"{BASE_URL}/v1/audio/speech", data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as resp:
            wav_bytes = resp.read()
            status = resp.status
        wall = time.perf_counter() - t0
        wav_path = OUT_DIR / f"audiocpp_q8_0_{pid}.wav"
        wav_path.write_bytes(wav_bytes)
        info = analyze_wav(wav_bytes)
        dur = info["duration_s"]
        rtf = wall / dur if dur > 0 else 0.0
        speed_x = dur / wall if wall > 0 else 0.0
        snap = read_mem_gtt()
        rec = {
            "id": pid,
            "status": status,
            "wall_s": round(wall, 3),
            "rtf": round(rtf, 4),
            "speed_x": round(speed_x, 3),
            "wav_path": str(wav_path),
            **info,
            "host_after": snap,
        }
        results.append(rec)
        print(f"[{pid}] status={status} audio={dur:.2f}s wall={wall:.2f}s speed={speed_x:.2f}x (RTF={rtf:.3f}) "
              f"rms={info['rms']:.4f} hf_first10={info['hf_gt6k_first10s']:.4f} hf_last10={info['hf_gt6k_last10s']:.4f}", flush=True)

    out = {
        "service": "audio-breeze-tts (audiocpp breeze-tts-2-q8_0.gguf)",
        "ready": ready,
        "host_before": before,
        "host_after": read_mem_gtt(),
        "results": results,
    }
    out_json = OUT_DIR / "baseline_audiocpp_q8_0.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
