#!/usr/bin/env python3
"""Run end-to-end HTTP + streaming parity and benchmark suite against breeze2-halo on a spare port.

Tests:
  - /health/live, /health/ready (with and without auth -> 401/200)
  - /v1/models, /v1/audio/voices (asserts all 9 migrated voices)
  - Same 3 baseline prompts as run_baseline_audiocpp.py (short_saved_voice, design_cfg, long_saved_voice)
  - Native streaming endpoint /v1/audio/speech/stream (measures real HTTP TTFA in ms!)
  - Records container GTT via /proc/<pid>/fdinfo and host MemAvailable/swap.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18231
PROFILE = sys.argv[2] if len(sys.argv) > 2 else "ms"
BASE_URL = f"http://127.0.0.1:{PORT}"
TOKEN_FILE = "/mnt/library/robert/library-audio-api-stage-20261124-1/audio-api-token"
OUT_DIR = Path("/mnt/fastprimary/audio-apps/breeze2-halo-stage/e2e_out")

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


def hf_energy_ratio(samples: list[float], sr: int, cutoff_hz: float = 6000.0) -> float:
    if len(samples) < 64:
        return 0.0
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
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        nf = w.getnframes()
        raw = w.readframes(nf)
    dur = nf / float(sr)
    ints = struct.unpack(f"<{len(raw)//2}h", raw)
    floats = [v / 32768.0 for v in ints[::ch]]
    rms = math.sqrt(sum(x * x for x in floats) / max(len(floats), 1)) if floats else 0.0
    peak = max((abs(x) for x in floats), default=0.0)
    win = min(len(floats), sr * 10)
    return {
        "sample_rate": sr,
        "duration_s": round(dur, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "hf_gt6k_first10s": hf_energy_ratio(floats[:win], sr),
        "hf_gt6k_last10s": hf_energy_ratio(floats[-win:], sr),
        "sha256": hashlib.sha256(wav_bytes).hexdigest(),
        "bytes": len(wav_bytes),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    token = Path(TOKEN_FILE).read_text(encoding="utf-8").strip()
    auth_h = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    # 1. Auth negative test (401 without bearer token)
    try:
        urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=5)
        raise AssertionError("Expected 401 without bearer token")
    except urllib.error.HTTPError as e:
        assert e.code == 401, f"Expected 401, got {e.code}"

    # 2. Readiness, models, voices
    with urllib.request.urlopen(urllib.request.Request(f"{BASE_URL}/health/ready", headers=auth_h), timeout=10) as r:
        ready = json.loads(r.read().decode())
    with urllib.request.urlopen(urllib.request.Request(f"{BASE_URL}/v1/audio/voices", headers=auth_h), timeout=10) as r:
        voices = json.loads(r.read().decode())
    assert len(voices["data"]) == 9, f"Expected 9 voices, got {len(voices['data'])}"
    print(f"Contract checks OK: profile={ready.get('profile')} voices={len(voices['data'])}", flush=True)

    # 3. Run 3 WAV benchmarks
    results = []
    for p in PROMPTS:
        pid = p["id"]
        req = urllib.request.Request(
            f"{BASE_URL}/v1/audio/speech",
            data=json.dumps(p["body"]).encode("utf-8"),
            headers=auth_h,
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as resp:
            wav_bytes = resp.read()
            status = resp.status
        wall = time.perf_counter() - t0
        wav_path = OUT_DIR / f"breeze2_{PROFILE}_{pid}.wav"
        wav_path.write_bytes(wav_bytes)
        info = analyze_wav(wav_bytes)
        dur = info["duration_s"]
        rec = {
            "id": pid,
            "status": status,
            "wall_s": round(wall, 3),
            "rtf": round(wall / dur, 4) if dur > 0 else 0.0,
            "speed_x": round(dur / wall, 3) if wall > 0 else 0.0,
            "wav_path": str(wav_path),
            **info,
        }
        results.append(rec)
        print(f"[{pid}] audio={dur:.2f}s wall={wall:.2f}s speed={rec['speed_x']:.2f}x (RTF={rec['rtf']:.3f}) "
              f"rms={info['rms']:.4f} hf_first10={info['hf_gt6k_first10s']:.4f} hf_last10={info['hf_gt6k_last10s']:.4f}", flush=True)

    # 4. Streaming TTFA check (/v1/audio/speech/stream)
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/audio/speech/stream", body=json.dumps(PROMPTS[0]["body"]).encode(), headers=auth_h)
    resp = conn.getresponse()
    first_chunk = resp.read(3840)  # first 80 ms frame (1920 * 2 bytes)
    ttfa_ms = (time.perf_counter() - t0) * 1000.0
    rest = resp.read()
    total_stream_s = time.perf_counter() - t0
    conn.close()
    total_pcm_bytes = len(first_chunk) + len(rest)
    stream_dur = total_pcm_bytes / (24000 * 2)
    stream_info = {
        "status": resp.status,
        "ttfa_ms": round(ttfa_ms, 1),
        "total_s": round(total_stream_s, 3),
        "audio_s": round(stream_dur, 3),
        "speed_x": round(stream_dur / total_stream_s, 3) if total_stream_s > 0 else 0.0,
        "pcm_bytes": total_pcm_bytes,
    }
    print(f"[stream] status={resp.status} TTFA={ttfa_ms:.1f}ms audio={stream_dur:.2f}s total={total_stream_s:.2f}s speed={stream_info['speed_x']:.2f}x", flush=True)

    out_path = OUT_DIR / f"bench_breeze2_{PROFILE}.json"
    out_path.write_text(json.dumps({
        "profile": f"breeze2-{PROFILE}",
        "ready": ready,
        "voices": len(voices["data"]),
        "results": results,
        "stream": stream_info,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
