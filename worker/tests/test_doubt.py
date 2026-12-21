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
