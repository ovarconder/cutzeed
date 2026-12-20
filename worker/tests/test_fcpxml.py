"""FCPXML: โครงสร้างถูก, เวลาลงเฟรม, ไม่กินช่วงที่เก็บ, marker อยู่ถูกที่"""

import xml.etree.ElementTree as ET
from fractions import Fraction
from urllib.parse import unquote

import pytest

from conftest import fixture
from cutzeed_worker.fcpxml import MediaInfo, build_fcpxml, parse_rate
from cutzeed_worker.pipeline import Params, analyze, load_transcript

NTSC = MediaInfo(duration=12.0, fps=Fraction(30000, 1001), width=1280, height=720)


def t(s: str) -> Fraction:
    """"1001/30000s" → Fraction วินาที"""
    return Fraction(s[:-1])


def parse(xml: str):
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>')
    return ET.fromstring(xml.split("\n", 2)[2])


def test_clips_are_frame_aligned_and_cover_intervals():
    iv = [(0.38, 1.0), (2.56, 8.52)]
    root = parse(build_fcpxml(NTSC, "/tmp/a.mp4", iv, None, "a"))
    frame = Fraction(1001, 30000)
    assert root.find("resources/format").get("frameDuration") == "1001/30000s"
    clips = root.findall(".//spine/asset-clip")
    assert len(clips) == 2
    offset = Fraction(0)
    for (s, e), c in zip(iv, clips):
        st, du, off = t(c.get("start")), t(c.get("duration")), t(c.get("offset"))
        assert (st / frame).denominator == 1 and (du / frame).denominator == 1
        assert st <= Fraction(s) and st + du >= Fraction(e)    # ปัดออก ไม่กินช่วงที่เก็บ
        assert st + du - Fraction(e) < frame and Fraction(s) - st < frame
        assert off == offset                                     # วางต่อกันไม่มีช่องว่าง
        offset += du
    assert t(root.find(".//sequence").get("duration")) == offset


def test_audio_only_uses_30fps_grid():
    info = MediaInfo(duration=5.0, fps=None, sample_rate=44100, channels=1)
    root = parse(build_fcpxml(info, "/tmp/a.wav", [(0.5, 2.0)], None, "a"))
    assert root.find("resources/format").get("frameDuration") == "1/30s"
    asset = root.find("resources/asset")
    assert asset.get("hasVideo") == "0" and asset.get("audioRate") == "44100"
    assert root.find(".//sequence").get("audioLayout") == "mono"


def test_markers_land_in_right_clip_at_source_time():
    iv = [(1.0, 3.0), (5.0, 9.0)]                 # ช่วงที่ 2 เริ่มที่เวลาตัดแล้ว 2.0
    timing = {"scenes": [{"label": "1", "time": 0.0}, {"label": "2", "time": 3.0}],
              "beats": [{"label": "2.1", "time": 4.5}]}
    root = parse(build_fcpxml(NTSC, "/tmp/a.mp4", iv, timing, "a"))
    c1, c2 = root.findall(".//spine/asset-clip")
    assert [m.get("value") for m in c1.findall("marker")] == ["หน้า 1"]
    m2 = c2.findall("marker")
    assert [m.get("value") for m in m2] == ["หน้า 2", "ภาพ 2.1"]
    # หน้า 2 ที่เวลาตัดแล้ว 3.0 = 1 วิ หลังต้นคลิปที่ 2 → ต้นฉบับ ~6.0
    assert abs(float(t(m2[0].get("start"))) - 6.0) < 0.04


def test_thai_name_and_path_are_escaped():
    xml = build_fcpxml(NTSC, "/tmp/คลิป รีวิว & ครีม.mp4", [(0, 1)], None, "รีวิว <ครีม> & เซรั่ม")
    root = parse(xml)
    assert root.find("resources/asset").get("name") == "รีวิว <ครีม> & เซรั่ม"
    src = root.find("resources/asset/media-rep").get("src")
    assert src.startswith("file:///") and " " not in src
    assert unquote(src).endswith("/คลิป รีวิว & ครีม.mp4")


def test_parse_rate():
    assert parse_rate("30000/1001") == Fraction(30000, 1001)
    assert parse_rate("0/0") is None and parse_rate(None) is None


@pytest.mark.parametrize("script", ["tomorrowland.script.txt", None])
def test_real_analysis_builds_valid_timeline(script):
    chunks, duration = load_transcript(fixture("tomorrowland.asr.json"))
    text = open(fixture(script), encoding="utf-8").read() if script else ""
    res = analyze(chunks, duration, text, Params())
    info = MediaInfo(duration=duration, fps=None)
    root = parse(build_fcpxml(info, "/tmp/tl.wav", res["intervals"], res["timing"], "tl"))
    clips = root.findall(".//spine/asset-clip")
    assert len(clips) == len(res["intervals"])
    seq = float(t(root.find(".//sequence").get("duration")))
    # ปัดออกได้ไม่เกิน 2 เฟรมต่อคลิป
    assert res["timing"]["total"] <= seq + 1e-6 <= res["timing"]["total"] + 2 / 30 * len(clips)
    if script:
        assert len(root.findall(".//marker")) == len(res["timing"]["scenes"]) + len(res["timing"]["beats"])


def test_markers_do_not_drift_over_many_clips():
    """ปัดเฟรมทีละคลิป (คลิปละ ≤ 2 เฟรม) ต้องไม่ทำให้ marker คลาดสะสม"""
    iv = [(1.0 + 2 * i + 0.013, 2.0 + 2 * i + 0.013) for i in range(20)]   # 20 คลิป คลิปละ 1 วิ
    timing = {"scenes": [{"label": "20", "time": 19.5}], "beats": []}      # กลางคลิปที่ 20
    info = MediaInfo(duration=60.0, fps=Fraction(30000, 1001))
    root = parse(build_fcpxml(info, "/tmp/a.mp4", iv, timing, "a"))
    last = root.findall(".//spine/asset-clip")[-1]
    m = last.find("marker")
    assert m is not None
    assert abs(float(t(m.get("start"))) - (iv[-1][0] + 0.5)) <= 1001 / 30000   # คลาดไม่เกิน 1 เฟรม
