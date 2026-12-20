"""ตัด เอ่อ/อ่า กลางท่อน"""

from test_restarts import chunk_from_words, to_pieces

from cutzeed_worker.llm_takes import apply_decisions
from cutzeed_worker.script import Script
from cutzeed_worker.takes import select_takes
from cutzeed_worker.timing import build_intervals

SCRIPT = Script.parse("วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เรา")
WORDS = [(1.0, 1.4, "วันนี้"), (1.4, 1.7, "จะมา"), (1.9, 2.4, "เอ่อ"), (2.6, 3.0, "รีวิว"),
         (3.0, 3.5, "เซรั่ม"), (3.5, 4.1, "ตัวใหม่"), (4.1, 4.5, "ของ"), (4.5, 5.1, "แบรนด์เรา")]


def test_mid_filler_is_cut_at_word_gaps():
    chunks = [chunk_from_words(0, WORDS)]
    kept = select_takes(chunks, SCRIPT, 60)
    c = chunks[0]
    assert c.inner_cuts == [(1.8, 2.5)]                    # กลางช่องว่างก่อน/หลัง "เอ่อ"
    assert c.category == "trimmed" and "เอ่อ" in c.reason
    assert build_intervals(kept, 10, 0.1, 0.8) == [(0.9, 1.8), (2.5, 5.2)]


def test_mid_filler_from_whisper_pieces():
    chunks = [chunk_from_words(0, to_pieces(WORDS))]
    select_takes(chunks, SCRIPT, 60)
    assert chunks[0].inner_cuts == [(1.8, 2.5)]


def test_consecutive_fillers_merge_into_one_cut():
    words = WORDS[:3] + [(2.4, 2.5, "อ่า")] + WORDS[3:]
    chunks = [chunk_from_words(0, words)]
    select_takes(chunks, SCRIPT, 60)
    assert chunks[0].inner_cuts == [(1.8, 2.55)]


def test_ambiguous_words_are_not_cut():
    """ "เออ" = ใช่, "อ่ะ" = คำลงท้าย → ไม่ตัด"""
    script = Script.parse("เออ ตัวนี้ดีจริงนะ ใช้แล้วชอบมากอ่ะ บอกเลย")
    words = [(1.0, 1.3, "เออ"), (1.4, 2.0, "ตัวนี้ดีจริงนะ"), (2.1, 2.5, "ใช้แล้ว"), (2.5, 2.9, "ชอบมาก"),
             (2.9, 3.1, "อ่ะ"), (3.2, 3.6, "บอกเลย")]
    chunks = [chunk_from_words(0, words)]
    select_takes(chunks, script, 60)
    assert chunks[0].inner_cuts == []


def test_filler_written_in_script_is_kept():
    script = Script.parse("วันนี้จะมา อืม รีวิวเซรั่มตัวใหม่ของแบรนด์เรา")
    words = WORDS[:2] + [(1.9, 2.4, "อืม")] + WORDS[3:]
    chunks = [chunk_from_words(0, words)]
    select_takes(chunks, script, 60)
    assert chunks[0].inner_cuts == []


def test_mid_filler_cut_without_script():
    chunks = [chunk_from_words(0, WORDS)]
    select_takes(chunks, Script.parse(""), 60)
    assert chunks[0].inner_cuts == [(1.8, 2.5)]


def test_mid_filler_cut_in_llm_mode():
    chunks = [chunk_from_words(0, WORDS)]
    kept = apply_decisions(chunks, [{"idx": 0, "action": "keep", "category": "keep",
                                     "reason": "", "replaced_by": None}])
    assert kept[0].inner_cuts == [(1.8, 2.5)]
