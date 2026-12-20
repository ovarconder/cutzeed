"""โหลดเสียง / หาช่วงเงียบ / เช็กว่ามีวิดีโอ (ffmpeg)"""

from __future__ import annotations

import re
import subprocess

import numpy as np

SR = 16000


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def has_video(path: str) -> bool:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", path])
    return "video" in r.stdout


def probe_media(path: str):
    """fps / ขนาด / เสียง / ความยาว ของไฟล์ (ใช้ทำ FCPXML)"""
    import json

    from .fcpxml import MediaInfo, parse_rate
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,width,height,r_frame_rate,sample_rate,channels:format=duration",
             "-of", "json", path])
    if r.returncode != 0:
        raise RuntimeError(f"อ่านข้อมูลไฟล์ไม่ได้: {r.stderr[:500]}")
    d = json.loads(r.stdout or "{}")
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    info = MediaInfo(duration=float(d.get("format", {}).get("duration") or 0),
                     has_audio=a is not None)
    if v is not None and parse_rate(v.get("r_frame_rate")):
        info.fps = parse_rate(v.get("r_frame_rate"))
        info.width, info.height = int(v.get("width") or 1920), int(v.get("height") or 1080)
    if a is not None:
        info.sample_rate = int(a.get("sample_rate") or 48000)
        info.channels = int(a.get("channels") or 2)
    return info


def load_audio(path: str) -> np.ndarray:
    """mono 16kHz float32"""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn",
                        "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"อ่านไฟล์เสียงไม่ได้: {r.stderr.decode(errors='ignore')[:500]}")
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0


def parse_silences(ffmpeg_stderr: str, duration: float) -> list[tuple[float, float]]:
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", ffmpeg_stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", ffmpeg_stderr)]
    return [(max(0.0, s), min(duration, ends[i] if i < len(ends) else duration))
            for i, s in enumerate(starts)]


def speech_from_silences(silences, duration: float, min_speech: float = 0.15):
    """ส่วนกลับของช่วงเงียบ = ช่วงที่มีเสียงพูด"""
    speech, cur = [], 0.0
    for s, e in silences:
        if s - cur >= min_speech:
            speech.append((cur, s))
        cur = e
    if duration - cur >= min_speech:
        speech.append((cur, duration))
    return speech


def detect_speech(path: str, duration: float, noise_db: float, min_sil: float):
    r = run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", path, "-vn",
             "-af", f"silencedetect=noise={noise_db}dB:d={min_sil}", "-f", "null", "-"])
    return speech_from_silences(parse_silences(r.stderr, duration), duration)


def waveform_peaks(path: str, bins: int = 3000) -> list[float]:
    a = load_audio(path)
    if len(a) == 0:
        return []
    n = max(1, len(a) // bins)
    a = np.abs(a[: n * (len(a) // n)]).reshape(-1, n).max(axis=1)
    peak = float(a.max()) or 1.0
    return [round(float(x) / peak, 3) for x in a]
