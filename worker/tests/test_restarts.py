"""เทคเสียที่พูดใหม่ทันทีโดยไม่หยุด (อยู่ในท่อนเดียวกัน)"""

from cutzeed_worker.chunk import Chunk
from cutzeed_worker.script import Script
from cutzeed_worker.takes import select_takes
from cutzeed_worker.timing import build_intervals


def chunk_from_words(idx, words):
    """words = [(start, end, word), ...]"""
    return Chunk(idx, words[0][0], words[-1][1], "".join(w for _, _, w in words),
                 [[s, e, w] for s, e, w in words])


SCRIPT = Script.parse("""
วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เรา
ทาแล้วผิวนุ่มขึ้นจริงภายในหนึ่งสัปดาห์
""")

# "วันนี้จะมารีวิว ครีม | วันนี้จะมารีวิว เซรั่ม ตัวใหม่ของแบรนด์เรา" — พูดผิดที่ "ครีม" แล้วเริ่มใหม่ทันที
RESTART = [(1.00, 1.40, "วันนี้"), (1.40, 1.70, "จะมา"), (1.70, 2.10, "รีวิว"), (2.10, 2.50, "ครีม"),
           (2.62, 3.00, "วันนี้"), (3.00, 3.30, "จะมา"), (3.30, 3.70, "รีวิว"), (3.70, 4.20, "เซรั่ม"),
           (4.20, 4.80, "ตัวใหม่"), (4.80, 5.20, "ของ"), (5.20, 5.80, "แบรนด์เรา")]
NEXT = [(6.5, 7.0, "ทาแล้ว"), (7.0, 7.6, "ผิวนุ่มขึ้นจริง"), (7.6, 8.4, "ภายในหนึ่งสัปดาห์")]


def test_restart_inside_chunk_is_cut():
    chunks = [chunk_from_words(0, RESTART), chunk_from_words(1, NEXT)]
    kept = select_takes(chunks, SCRIPT, 60)
    c = chunks[0]
    assert c.action == "keep"
    # เทคแรกเริ่มที่ต้นท่อน → เลื่อนจุดเริ่มไปที่รอยต่อก่อน "วันนี้" รอบสอง (กลางช่องว่าง 2.50–2.62)
    assert c.speech_start == 2.56
    assert c.category == "trimmed" and "พูดใหม่ทันที" in c.reason
    iv = build_intervals(kept, 10, 0.0, 0.8)
    assert iv[0][0] == 2.56


def test_restart_in_middle_of_chunk_makes_inner_cut():
    words = [(0.5, 1.0, "สวัสดีครับ")] + RESTART
    script = Script.parse("สวัสดีครับ วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เรา")
    chunks = [chunk_from_words(0, words)]
    kept = select_takes(chunks, script, 60)
    c = chunks[0]
    assert c.inner_cuts == [(1.0, 2.56)]                   # ตัด "วันนี้จะมารีวิวครีม" ออก
    iv = build_intervals(kept, 10, 0.1, 0.8)
    assert iv == [(0.4, 1.0), (2.56, 5.9)]                 # ไม่เผื่อ pad เข้าไปในช่วงที่ตัด


def test_repeated_phrase_in_script_is_not_cut():
    """สคริปต์พูดซ้ำจริง ("ตัวนี้...ตัวนี้...") → ห้ามตัด"""
    script = Script.parse("ตัวนี้ดีมากเลยครับ ตัวนี้ถูกด้วยนะครับ")
    words = [(1.0, 1.5, "ตัวนี้"), (1.5, 2.0, "ดีมาก"), (2.0, 2.5, "เลยครับ"),
             (2.6, 3.1, "ตัวนี้"), (3.1, 3.6, "ถูกด้วย"), (3.6, 4.1, "นะครับ")]
    chunks = [chunk_from_words(0, words)]
    select_takes(chunks, script, 60)
    assert chunks[0].inner_cuts == [] and chunks[0].speech_start == 1.0
    assert chunks[0].category == "keep"


def test_short_stutter_is_not_cut():
    """ซ้ำสั้นๆ ไม่ถึงเกณฑ์ (เช่น "ค่ะ ค่ะ") → ไม่ยุ่ง"""
    script = Script.parse("ทาแล้วผิวนุ่มขึ้นจริงค่ะ")
    words = [(1.0, 1.5, "ทาแล้ว"), (1.5, 2.2, "ผิวนุ่มขึ้นจริง"), (2.2, 2.5, "ค่ะ"), (2.5, 2.8, "ค่ะ")]
    chunks = [chunk_from_words(0, words)]
    select_takes(chunks, script, 60)
    assert chunks[0].inner_cuts == [] and chunks[0].category == "keep"


def to_pieces(words, size=2):
    """จำลองแบบ Whisper: หั่นคำไทยเป็นเศษ 2 ตัวอักษร เวลาเฉลี่ยตามสัดส่วน"""
    out = []
    for s, e, w in words:
        parts = [w[i:i + size] for i in range(0, len(w), size)]
        for k, p in enumerate(parts):
            out.append((round(s + (e - s) * k / len(parts), 3),
                        round(s + (e - s) * (k + 1) / len(parts), 3), p))
    return out


def test_group_words_from_whisper_pieces():
    from cutzeed_worker.words import group_words
    toks = [[0.0, 0.1, "เล"], [0.1, 0.2, "ื่"], [0.2, 0.3, "อน"],
            [0.3, 0.4, "ฟ"], [0.4, 0.5, "ี"], [0.5, 0.6, "ด"]]
    assert group_words(toks) == [[0.0, 0.3, "เลื่อน", None], [0.3, 0.6, "ฟีด", None]]
    # มีความมั่นใจรายเศษ → คำใช้ค่าต่ำสุดของเศษที่ประกอบกัน
    probs = [0.9, 0.4, 0.8, 0.95, 0.9, 0.99]
    toks = [t + [p] for t, p in zip(toks, probs)]
    assert [w[3] for w in group_words(toks)] == [0.4, 0.9]


def test_restart_with_whisper_pieces():
    """ข้อมูลจริงจาก Whisper เป็นเศษ → ยังจับเทคเสียกลางท่อนได้ และตัดที่รอยต่อคำ"""
    words = [(0.5, 1.0, "สวัสดีครับ")] + RESTART
    script = Script.parse("สวัสดีครับ วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เรา")
    chunks = [chunk_from_words(0, to_pieces(words))]
    select_takes(chunks, script, 60)
    assert chunks[0].inner_cuts == [(1.0, 2.56)]


def test_head_filler_from_whisper_pieces_is_trimmed():
    """ "เอ่อ" มาเป็นเศษ ('เอ่','อ') → ต้องรวมเป็นคำก่อนถึงจะรู้ว่าเป็น filler (ก่อนแก้ ไม่ถูกตัด)"""
    script = Script.parse("วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เรา")
    words = [(0.5, 1.1, "เอ่อ"), (1.3, 1.7, "วันนี้"), (1.7, 2.0, "จะมา"), (2.0, 2.4, "รีวิว"),
             (2.4, 2.9, "เซรั่ม"), (2.9, 3.5, "ตัวใหม่"), (3.5, 3.9, "ของ"), (3.9, 4.5, "แบรนด์เรา")]
    chunks = [chunk_from_words(0, to_pieces(words))]
    select_takes(chunks, script, 60)
    assert chunks[0].speech_start == 1.3
