#!/bin/bash
# ดับเบิลคลิกเพื่อเปิด CutZeed Editor (http://localhost:5555)
# ครั้งแรกจะติดตั้งของที่ต้องใช้ให้เอง
cd "$(dirname "$0")/worker" || exit 1

need() { command -v "$1" >/dev/null 2>&1; }
if ! need ffmpeg || ! need uv; then
  if need brew; then
    need ffmpeg || brew install ffmpeg
    need uv || brew install uv
  else
    echo "ต้องมี Homebrew ก่อน (https://brew.sh) แล้วรัน:  brew install ffmpeg uv"
    read -n 1 -s -r -p "กดปุ่มใดก็ได้เพื่อปิด"; exit 1
  fi
fi

if [ "$(uname -m)" = "arm64" ]; then ASR=mlx; else ASR=faster; fi
uv run --extra editor --extra "$ASR" cutzeed-editor "$@"
