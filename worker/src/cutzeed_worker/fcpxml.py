"""สร้าง FCPXML (Final Cut Pro / DaVinci Resolve) จากช่วงที่เก็บ — pure

timeline = คลิปต้นฉบับที่ตัดตามช่วงที่เก็บ วางต่อกัน + marker ตามเลขหน้า / จุด "/"
เวลาต้องลงเฟรม: จุดเริ่มปัดลง จุดจบปัดขึ้น (เก็บเผื่อ ไม่กินเสียงพูด)
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

FCPXML_VERSION = "1.10"
AUDIO_ONLY_FPS = Fraction(30)      # ไฟล์เสียงล้วนก็ต้องมีตารางเฟรม → ใช้ 30 fps


@dataclass
class MediaInfo:
    duration: float
    fps: Fraction | None = None     # None = ไม่มีวิดีโอ
    width: int = 1920
    height: int = 1080
    sample_rate: int = 48000
    channels: int = 2
    has_audio: bool = True

    @property
    def has_video(self) -> bool:
        return self.fps is not None


def parse_rate(s: str | None) -> Fraction | None:
    """"30000/1001" → Fraction; "0/0" หรือว่าง → None"""
    try:
        f = Fraction(s)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return f if f > 0 else None


class FrameGrid:
    def __init__(self, fps: Fraction):
        self.frame = 1 / fps                   # วินาทีต่อเฟรม (เช่น 1001/30000)

    def floor(self, t: float) -> int:
        return math.floor(Fraction(t) / self.frame + Fraction(1, 10**6))

    def ceil(self, t: float) -> int:
        return math.ceil(Fraction(t) / self.frame - Fraction(1, 10**6))

    def time(self, frames: int) -> str:
        """จำนวนเฟรม → เวลาแบบ FCPXML เช่น "1001/30000s", "0s" """
        v = self.frame * frames
        if v == 0:
            return "0s"
        return f"{v.numerator}s" if v.denominator == 1 else f"{v.numerator}/{v.denominator}s"


def build_fcpxml(info: MediaInfo, media_path: str, intervals, timing: dict | None,
                 name: str) -> str:
    """intervals = [(s, e)] เวลาในต้นฉบับ; timing = ผลของ timing_map (ใช้ scenes/beats ทำ marker)"""
    grid = FrameGrid(info.fps or AUDIO_ONLY_FPS)
    total_frames = grid.ceil(info.duration)

    clips = []                                  # (start_frame, dur_frames, offset_frame, (s, e))
    offset = 0
    for s, e in intervals:
        a, b = grid.floor(s), min(grid.ceil(e), total_frames)
        if b <= a:
            continue
        clips.append((a, b - a, offset, (s, e)))
        offset += b - a

    root = ET.Element("fcpxml", version=FCPXML_VERSION)
    res = ET.SubElement(root, "resources")
    fmt = {"id": "r1", "frameDuration": grid.time(1),
           "width": str(info.width), "height": str(info.height)}
    ET.SubElement(res, "format", fmt)
    asset = ET.SubElement(res, "asset", {
        "id": "r2", "name": name, "start": "0s", "duration": grid.time(total_frames),
        "hasVideo": "1" if info.has_video else "0", "format": "r1",
        "hasAudio": "1" if info.has_audio else "0", "audioSources": "1",
        "audioChannels": str(info.channels), "audioRate": str(info.sample_rate)})
    ET.SubElement(asset, "media-rep", kind="original-media",
                  src=Path(media_path).resolve().as_uri())

    event = ET.SubElement(ET.SubElement(root, "library"), "event", name="CutZeed")
    project = ET.SubElement(event, "project", name=f"{name} (CutZeed)")
    seq = ET.SubElement(project, "sequence", {
        "format": "r1", "duration": grid.time(offset), "tcStart": "0s", "tcFormat": "NDF",
        "audioLayout": "stereo" if info.channels >= 2 else "mono",
        "audioRate": "44.1k" if info.sample_rate == 44100 else "48k"})   # sequence ใช้ค่ามาตรฐาน
    spine = ET.SubElement(seq, "spine")
    elems = []
    for i, (a, d, off, _) in enumerate(clips, 1):
        elems.append(ET.SubElement(spine, "asset-clip", {
            "ref": "r2", "name": f"{name} #{i}", "offset": grid.time(off),
            "start": grid.time(a), "duration": grid.time(d), "format": "r1", "tcFormat": "NDF"}))

    # marker: เวลาในคลิปที่ตัดแล้ว (คิดจากช่วงจริง ก่อนปัดเฟรม) → เวลาในต้นฉบับ → ใส่ในคลิปนั้น
    # (ไม่คิดจาก offset ของ timeline เพราะการปัดเฟรมทำให้คลาดสะสมทีละคลิป)
    marks = []
    if timing:
        marks += [(sc["time"], f"หน้า {sc['label']}") for sc in timing.get("scenes", [])]
        marks += [(b["time"], f"ภาพ {b['label']}") for b in timing.get("beats", [])]
    for t, label in sorted(marks):
        acc = 0.0
        for (a, d, off, (s, e)), el in zip(clips, elems):
            if t < acc + (e - s) or el is elems[-1]:
                f = min(max(grid.floor(s + max(0.0, t - acc)), a), a + d - 1)
                ET.SubElement(el, "marker", start=grid.time(f),
                              duration=grid.time(1), value=label)
                break
            acc += e - s

    ET.indent(root, space=" ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n\n' + body + "\n"
