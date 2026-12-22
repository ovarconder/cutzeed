"""คำที่น่าจะถอดเสียงผิด (ความมั่นใจของตัวถอดเสียง) — ข้อความสมมติ"""

from cutzeed_worker.chunk import Chunk
from cutzeed_worker.doubt import doubt_level
from cutzeed_worker.pipeline import Params, analyze


def test_doubt_level():
    assert [doubt_level(p) for p in (None, 0.9, 0.5, 0.45, 0.29, 0.0)] == [0, 0, 0, 1, 2, 2]


def test_analysis_marks_doubtful_words():
    words = [[1.0, 1.4, "วันนี้", 0.98], [1.4, 1.8, "ขาย", 0.95], [1.8, 2.3, "ขนม", 0.21],
             [2.3, 2.8, "อร่อย", 0.42]]
    c = Chunk(0, 1.0, 2.8, "วันนี้ขายขนมอร่อย", words)
    res = analyze([c], 4.0, "", Params(), decisions=[{"idx": 0, "action": "keep", "category": "keep",
                                                      "reason": "", "replaced_by": None}])
    w = res["chunks"][0]["words"]
    assert [x["w"] for x in w] == ["วันนี้", "ขาย", "ขนม", "อร่อย"]
    assert [x["doubt"] for x in w] == [0, 0, 2, 1]
    assert all(x["kept"] for x in w)


def test_old_transcript_without_confidence():
    c = Chunk(0, 1.0, 2.0, "วันนี้ขายขนม", [[1.0, 1.5, "วันนี้"], [1.5, 2.0, "ขายขนม"]])
    res = analyze([c], 3.0, "", Params(), decisions=[])
    assert {x["doubt"] for x in res["chunks"][0]["words"]} == {0}
    assert {x["p"] for x in res["chunks"][0]["words"]} == {None}


def test_hallucinated_text_becomes_silent_chunk():
    """Whisper หลอนคำซ้ำวน / ข้อความยาวเกินพูดทัน → ท่อนไม่มีคำพูด (ข้อความสมมติ)"""
    from cutzeed_worker.chunk import Chunk
    from cutzeed_worker.doubt import looks_hallucinated
    loop = "ขอบคุณ" * 30
    assert looks_hallucinated(loop, 5.0)                          # ซ้ำวน
    assert looks_hallucinated("ร้านเปิดทุกวันส่งฟรีถึงบ้านเลยนะคะ", 0.3)   # 30 ตัวอักษรใน 0.3 วิ
    assert not looks_hallucinated("ร้านเปิดทุกวันส่งฟรีถึงบ้านเลยนะคะ", 2.5)
    assert not looks_hallucinated("ค่ะ ค่ะ", 0.1)                  # สั้นเกินจะตัดสิน
    c = Chunk.from_cache({"idx": 0, "start": 1.0, "end": 1.2, "text": loop,
                          "words": [[1.0, 1.1, "ขอบ"], [1.1, 1.2, "คุณ"]]})
    assert c.text == "" and c.words == []
