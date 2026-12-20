from cutzeed_worker.chunk import Chunk
from cutzeed_worker.script import Script
from cutzeed_worker.takes import prepare_chunk, select_takes

SCRIPT = Script.parse("""
1
วันนี้เราจะมาเล่าเรื่องน้ำปลาไทย
น้ำปลาเป็นเครื่องปรุงที่อยู่คู่ครัวไทยมานาน
หลายคนอาจไม่รู้ว่ามันทำจากปลากะตักและเกลือ
""")


def mk(idx, s, e, text):
    toks = [text[i:i + 4] for i in range(0, len(text), 4)]
    n = max(1, len(toks))
    words = [[s + (e - s) * k / n, s + (e - s) * (k + 1) / n, t] for k, t in enumerate(toks)]
    return Chunk(idx, s, e, text, words)


def test_retake_keeps_last_take():
    chunks = [mk(0, 0, 1, "วันนี้เราจะมาเล่าเรื่องน้ำปา"),
              mk(1, 2, 4, "วันนี้เราจะมาเล่าเรื่องน้ำปลาไทย"),
              mk(2, 5, 8, "น้ำปลาเป็นเครื่องปรุงที่อยู่คู่ครัวไทยมานาน")]
    select_takes(chunks, SCRIPT, 60)
    assert [c.category for c in chunks] == ["retake", "keep", "keep"]


def test_filler_and_off_script():
    chunks = [mk(0, 0, 0.5, "เอ่อ"),
              mk(1, 1, 3, "วันนี้เราจะมาเล่าเรื่องน้ำปลาไทย"),
              mk(2, 4, 5, "เดี๋ยวพูดใหม่นะ"),
              mk(3, 6, 9, "น้ำปลาเป็นเครื่องปรุงที่อยู่คู่ครัวไทยมานาน")]
    select_takes(chunks, SCRIPT, 60)
    assert [c.category for c in chunks] == ["filler", "keep", "off_script", "keep"]


def test_trim_tail_of_broken_continuation():
    chunks = [mk(0, 0, 6, "วันนี้เราจะมาเล่าเรื่องน้ำปลาไทยน้ำปลาเป็นเครื่องปรุงที่อยู่คู่ครัวไทยมานานหลายคนอาจไม่รู้ว่ามันทำจากปาก"),
              mk(1, 7, 10, "หลายคนอาจไม่รู้ว่ามันทำจากปลากะตักและเกลือ")]
    select_takes(chunks, SCRIPT, 60)
    assert chunks[0].category == "trimmed" and 3.0 < chunks[0].cut_end < 5.5
    assert chunks[1].category == "keep"


def test_whisper_split_english_words_are_merged():
    sc = Script.parse("เวทีนี้ชื่อ Consciencia ครับ\n\nคำอ่าน\nConsciencia = คอน-เซียน-เซีย")
    c = Chunk(0, 0, 2, "เวทีนี้ชื่อ Consciencia ครับ",
              [[0, .5, "เวทีนี้ชื่อ"], [.5, .8, " Cons"], [.8, 1, "ci"], [1, 1.3, "encia"], [1.3, 2, " ครับ"]])
    prepare_chunk(c, sc)
    assert "คอนเซียนเซีย" in c.norm_text


def test_no_script_drops_only_fillers():
    chunks = [mk(0, 0, 1, "เอ่อ"), mk(1, 2, 3, "อะไรก็ได้")]
    kept = select_takes(chunks, Script.parse(""), 60)
    assert [c.idx for c in kept] == [1]
