from conftest import fixture
from cutzeed_worker.chunk import Chunk
from cutzeed_worker.pipeline import Params, analyze, load_transcript
from cutzeed_worker.timing import build_intervals, srt_text, to_edited


def ch(idx, s, e):
    c = Chunk(idx, s, e)
    c.speech_start, c.speech_end = s, e
    return c


def test_build_intervals_merges_consecutive_short_pause():
    iv = build_intervals([ch(0, 1.0, 2.0), ch(1, 2.5, 3.0), ch(3, 3.2, 4.0)], 10, 0.1, 0.8)
    # 0 กับ 1 ติดกันและเงียบสั้น → รวม; 3 ไม่ต่อจาก 1 (ท่อน 2 ถูกทิ้ง) แต่ทับกันหลังเผื่อ → รวม
    assert iv == [(0.9, 4.1)]


def test_build_intervals_keeps_gap_after_dropped_chunk():
    iv = build_intervals([ch(0, 1.0, 2.0), ch(2, 3.0, 4.0)], 10, 0.1, 0.8)
    assert iv == [(0.9, 2.1), (2.9, 4.1)]


def test_cut_end_used():
    c = ch(0, 1.0, 5.0)
    c.cut_end = 3.0
    assert build_intervals([c], 10, 0.0, 0.8) == [(1.0, 3.0)]


def test_to_edited():
    iv = [(1.0, 2.0), (5.0, 6.0)]
    assert to_edited(0.5, iv) == 0.0
    assert to_edited(1.5, iv) == 0.5
    assert to_edited(3.0, iv) == 1.0      # อยู่ในส่วนที่ตัด → เลื่อนไปต้นช่วงถัดไป
    assert to_edited(5.5, iv) == 1.5


def test_user_kept_off_script_chunk_gets_subtitle():
    """ท่อนนอกสคริปต์ที่ผู้ใช้กดเก็บเอง ต้องมีซับ (ใช้ข้อความจาก ASR) และซับต้องไม่ทับกัน"""
    chunks, duration = load_transcript(fixture("tomorrowland.asr.json"))
    script = open(fixture("tomorrowland.script.txt"), encoding="utf-8").read()
    res = analyze(chunks, duration, script, Params(), overrides={"29": "keep"})
    subs = res["timing"]["subtitles"]
    assert any(s["text"] == "แล้วจะให้ข้าดีที่ของด้วยจริงนี้" for s in subs)
    for a, b in zip(subs, subs[1:]):
        assert a["end"] <= b["start"]


def test_srt():
    s = srt_text([{"start": 0.12, "end": 61.5, "text": "สวัสดี"}])
    assert s == "1\n00:00:00,120 --> 00:01:01,500\nสวัสดี\n"
