"""ให้ AI แก้คำผิดในซับ (โหมดไม่มีสคริปต์) — client ปลอม ไม่เรียก API จริง"""

import json
from contextlib import contextmanager
from types import SimpleNamespace

from conftest import fixture
from cutzeed_worker.chunk import Chunk
from cutzeed_worker.llm import cached_fixes, fix_subtitles
from cutzeed_worker.llm_fix import accept_fixes, build_fix_prompt, plausible_fix
from cutzeed_worker.pipeline import Params, analyze, load_transcript


class FakeFixClient:
    def __init__(self, fixes):
        self.calls, self.fixes = [], fixes
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    @contextmanager
    def _stream(self, **kw):
        self.calls.append(kw)
        text = json.dumps({"fixes": self.fixes}, ensure_ascii=False)
        msg = SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                              content=[SimpleNamespace(type="text", text=text)],
                              usage=SimpleNamespace(input_tokens=10, output_tokens=5))
        yield SimpleNamespace(get_final_message=lambda: msg)


def ch(idx, text):
    return Chunk(idx, idx * 2.0, idx * 2.0 + 1.5, text, [])


def test_plausible_fix():
    assert plausible_fix("ก็ปราศาตบายนแล้ว", "ก็ปราสาทบายนแล้ว")             # สะกดผิด
    assert plausible_fix("ส่งไปเบลลเยี่ยม", "ส่งไปเบลเยียม")
    assert not plausible_fix("ทาแล้วหน้าใส", "ครีมตัวนี้ขายดีที่สุดในประเทศไทย")  # แต่งใหม่
    # ทับศัพท์ → ชื่ออังกฤษ: ยอมเฉพาะชื่อที่อยู่ในบริบทของผู้ใช้
    assert plausible_fix("คอนซีเซียครับ", "Consciencia ครับ", "เวทีชื่อ Consciencia")
    assert not plausible_fix("คอนซีเซียครับ", "Consciencia ครับ", "")
    assert not plausible_fix("คอนซีเซียครับ", "Consciencia สวยมากเลยครับ", "Consciencia")


def test_accept_fixes_filters_bad_answers():
    chunks = [ch(0, "ก็ปราศาตบายนแล้ว"), ch(1, "ทาแล้วหน้าใส")]
    fixes = [{"idx": 0, "text": "ก็ปราสาทบายนแล้ว"},
             {"idx": 1, "text": "ครีมตัวนี้ขายดีที่สุดในประเทศไทย"},   # แต่งใหม่ → ไม่รับ
             {"idx": 9, "text": "ไม่มีท่อนนี้"}, {"idx": 0}, "ขยะ"]
    assert accept_fixes(chunks, fixes) == {0: "ก็ปราสาทบายนแล้ว"}


def test_prompt_marks_context_as_data():
    p = build_fix_prompt([ch(0, "สวัสดีครับ"), ch(1, "  ")], "ร้านชื่อ ครัวคุณยาย")
    assert "<บริบทจากเจ้าของคลิป>\nร้านชื่อ ครัวคุณยาย\n</บริบทจากเจ้าของคลิป>" in p
    assert "#0 สวัสดีครับ" in p and "#1" not in p


def test_fix_subtitles_cache_per_context(tmp_path):
    chunks = [ch(0, "ก็ปราศาตบายนแล้ว")]
    path = str(tmp_path / "fix.json")
    fake = FakeFixClient([{"idx": 0, "text": "ก็ปราสาทบายนแล้ว"}])
    quiet = lambda m: None
    assert cached_fixes(chunks, "บายน", path, "claude-opus-5-5") is None
    out = fix_subtitles(chunks, "บายน", path, "claude-opus-5-5", client=fake, log=quiet)
    assert out == [{"idx": 0, "text": "ก็ปราสาทบายนแล้ว"}]
    assert fake.calls[0]["output_config"]["format"]["schema"]["required"] == ["fixes"]
    fix_subtitles(chunks, "บายน", path, "claude-opus-5-5", client=fake, log=quiet)
    assert len(fake.calls) == 1                              # cache
    assert cached_fixes(chunks, "บายน", path, "claude-opus-5-5") == out
    fix_subtitles(chunks, "บริบทใหม่", path, "claude-opus-5-5", client=fake, log=quiet)
    assert len(fake.calls) == 2                              # บริบทเปลี่ยน → ถามใหม่


def test_analyze_uses_fixed_text_only_without_script():
    chunks, duration = load_transcript(fixture("tomorrowland.asr.json"))
    fixed = {3: "เลื่อนฟีดอยู่ดีๆ ก็เจอโพสต์นี้ครับ (แก้แล้ว)"}
    res = analyze(chunks, duration, "", Params(), subtitle_text=fixed)
    assert fixed[3] in [s["text"] for s in res["timing"]["subtitles"]]
    assert res["chunks"][3]["text_fixed"] == fixed[3]
    assert res["chunks"][3]["text"] == chunks[3].text        # ข้อความเดิมยังอยู่
    script = open(fixture("tomorrowland.script.txt"), encoding="utf-8").read()
    res = analyze(chunks, duration, script, Params(), subtitle_text=fixed)
    assert fixed[3] not in [s["text"] for s in res["timing"]["subtitles"]]   # มีสคริปต์ → ใช้สคริปต์


def test_real_fixes_bring_subtitles_closer_to_script():
    """คำตอบจริง (sonnet-5-5) กับ Tomorrowland: ซับหลังแก้ต้องใกล้สคริปต์ (เฉลย) ขึ้น"""
    from rapidfuzz import fuzz
    from cutzeed_worker.script import Script, norm
    chunks, duration = load_transcript(fixture("tomorrowland.asr.json"))
    d = json.load(open(fixture("tomorrowland.llm_fix_v1.json"), encoding="utf-8"))
    fixes = accept_fixes(chunks, d["fixes"], d["context"])
    assert fixes[6] == "Consciencia ครับ"                   # ทับศัพท์ → ชื่อจากบริบท
    script = Script.parse(open(fixture("tomorrowland.script.txt"), encoding="utf-8").read())

    def score(st):
        res = analyze(chunks, duration, "", Params(), subtitle_text=st)
        return fuzz.ratio(norm("".join(s["text"] for s in res["timing"]["subtitles"])),
                          script.norm_text)
    assert score(fixes) > score({}) + 2


def test_subtitle_texts_manual_wins():
    from cutzeed_worker.llm_fix import subtitle_texts
    chunks = [ch(0, "ก"), ch(1, "ข"), ch(2, "ค")]
    out = subtitle_texts(chunks, {0: "AI0", 1: "AI1", 9: "ไม่มี"},
                         {"1": " แก้ \n เอง ", "2": "", "7": "ไม่มี", "x": "ขยะ"})
    assert out == {0: "AI0", 1: "แก้ เอง", 2: ""}


def test_split_fixes_sure_vs_unsure():
    """คลิปจริง (ร้านอาหาร): ไม่มีบริบท AI เปลี่ยนชื่อถนนเอง → ต้องเป็นตัวเลือก ไม่ใช่แก้เลย"""
    from cutzeed_worker.llm_fix import split_fixes
    chunks = [ch(0, "ใบกระเภาชั้นดี"), ch(1, "ก็มาทางสุขสวัสด์นะครับ"),
              ch(2, "ช่วงนี้เรามีโปมันช่วงนี้เรามีโปรโมชั่นนะครับ")]
    fixes = [{"idx": 0, "text": "ใบกะเพราชั้นดี", "sure": True},
             {"idx": 1, "text": "ก็มาทางสุขุมวิทนะครับ", "sure": False},     # AI บอกเองว่าเดา
             {"idx": 2, "text": "ช่วงนี้เรามีโปรโมชั่นนะครับ", "sure": True}]  # ตัดคำออกเยอะ → ไม่ชัวร์
    sure, unsure = split_fixes(chunks, fixes)
    assert sure == {0: "ใบกะเพราชั้นดี"}
    assert set(unsure) == {1, 2}
    assert split_fixes(chunks, [{"idx": 0, "text": "ใบกะเพราชั้นดี"}])[0] == {0: "ใบกะเพราชั้นดี"}  # คำตอบเก่าไม่มี sure


def test_word_fixes_whole_clip():
    """คลิปจริง: "กระเภา" (ถอดเสียงผิด) หลายจุด → แก้ครั้งเดียวเป็น "กะเพรา" ทุกจุด; แก้เองรายบรรทัดยังชนะ"""
    from cutzeed_worker.llm_fix import apply_words, clean_words, subtitle_texts
    words = clean_words([{"from": " กระเภา ", "to": "กะเพรา"}, {"from": "ก", "to": "x"},      # สั้นไป → ไม่รับ
                         {"from": "รุชาต", "to": "รสชาติ"}, {"from": "เดิม", "to": "เดิม"}, "ขยะ"])
    assert words == [{"from": "กระเภา", "to": "กะเพรา"}, {"from": "รุชาต", "to": "รสชาติ"}]
    assert apply_words("ใบกระเภาชั้นดี กระเภาแดง", words) == "ใบกะเพราชั้นดี กะเพราแดง"
    chunks = [ch(0, "ร้านกระเภาในหมู"), ch(1, "รุชาต"), ch(2, "ไม่มีคำผิด"), ch(3, "กระเภาแดง")]
    out = subtitle_texts(chunks, {0: "ร้านกระเภานายหมู"}, {"3": "แก้เองทั้งบรรทัด"}, words)
    assert out == {0: "ร้านกะเพรานายหมู", 1: "รสชาติ", 3: "แก้เองทั้งบรรทัด"}
    # คำยาวแทนก่อน: "กระเภาแดง" → "กะเพราแดงพิเศษ" ไม่ถูก "กระเภา" แย่งแทนก่อน
    assert apply_words("กระเภาแดง", clean_words(words + [{"from": "กระเภาแดง", "to": "กะเพราแดงพิเศษ"}])) == "กะเพราแดงพิเศษ"
