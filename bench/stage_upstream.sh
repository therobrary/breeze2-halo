#!/usr/bin/env bash
set -euo pipefail

STAGE=/mnt/fastprimary/audio-apps/breeze2-halo-stage/upstream
mkdir -p "$STAGE"

printf '%s\n' '-- 1. Clone breezeblue-ai/breeze-tts --'
if [ ! -d "$STAGE/breeze-tts/.git" ]; then
    git clone --depth 1 https://github.com/breezeblue-ai/breeze-tts.git "$STAGE/breeze-tts"
else
    echo "breeze-tts already present"
fi
git -C "$STAGE/breeze-tts" rev-parse HEAD

printf '%s\n' '-- 2. Download BreezeBlue/Breeze-TTS-2 checkpoint (including audio_tokenizer/) --'
mkdir -p "$STAGE/Breeze-TTS-2"
sudo -n docker run --rm \
    --memory=8g --cpus=4 \
    -v "$STAGE/Breeze-TTS-2:/out" \
    rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0 \
    python3 -c '
import os, sys
try:
    from huggingface_hub import snapshot_download
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import snapshot_download

p = snapshot_download(
    repo_id="BreezeBlue/Breeze-TTS-2",
    local_dir="/out",
    local_dir_use_symlinks=False,
)
print("Downloaded to:", p)
'

printf '%s\n' '-- 3. Verify staged files --'
ls -lh "$STAGE/Breeze-TTS-2"
ls -lh "$STAGE/Breeze-TTS-2/audio_tokenizer"
