"""โหมดไม่มีสคริปต์ด้วย LLM — ใช้ client ปลอม ไม่เรียก API จริง"""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from conftest import fixture
from cutzeed_worker.chunk import Chunk
from cutzeed_worker.llm import LLMError, decide_takes
from cutzeed_worker.llm_takes import apply_decisions, build_user_prompt, candidates
from cutzeed_worker.pipeline import Params, analyze, load_transcript


def chunk(idx, s, e, text):
    return Chunk(idx, s, e, text, [])


def sample():
    return [chunk(0, 0.5, 2.0, "สวัสดีครับวันนี้จะมารีวิว"),
            chunk(1, 2.5, 3.0, "เอ่อ"),
            chunk(2, 3.5, 6.0, "สวัสดีครับ วันนี้จะมารีวิวครีมตัวใหม่"),
            chunk(3, 6.5, 7.5, "เดี๋ยวพูดใหม่"),
            chunk(4, 8.0, 11.0, "ทาแล้วหน้าใสขึ้นจริง")]


class FakeClient:
    """เลียนแบบ client.beta.messages.stream(...) → get_final_message()"""

    def __init__(self, decisions=None, stop_reason="end_turn"):
        self.calls = []
        self.decisions, self.stop_reason = decisions or [], stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    @contextmanager
    def _stream(self, **kw):
        self.calls.append(kw)
        text = json.dumps({"decisions": self.decisions}, ensure_ascii=False)
        msg = SimpleNamespace(stop_reason=self.stop_reason, model=kw["model"],
                              content=[SimpleNamespace(type="text", text=text)],
                              usage=SimpleNamespace(input_tokens=100, output_tokens=50))
        yield SimpleNamespace(get_final_message=lambda: msg)


DECISIONS = [
    {"idx": 0, "action": "drop", "category": "retake", "reason": "เทคเก่า → ใช้ท่อน #2 แทน",
     "replaced_by": 2},
    {"idx": 2, "action": "keep", "category": "keep", "reason": "", "replaced_by": None},
    {"idx": 3, "action": "drop", "category": "off_script", "reason": "คุยกับตัวเอง",
     "replaced_by": None},
    {"idx": 4, "action": "keep", "category": "keep", "reason": "", "replaced_by": None},
]

# ผลที่ทิ้งถูกตามเฉลย (โหมดสคริปต์) ของคลิป Tomorrowland
TL_SHOULD_DROP = {0, 1, 2, 5, 6, 28, 29}


def test_prompt_skips_filler_chunks():
    cands = candidates(sample())
    assert [c.idx for c in cands] == [0, 2, 3, 4]
    p = build_user_prompt(cands)
    assert "#2 [3.50-6.00] สวัสดีครับ วันนี้จะมารีวิวครีมตัวใหม่" in p
    assert "เอ่อ" not in p


def test_apply_decisions():
    chunks = sample()
    kept = apply_decisions(chunks, DECISIONS)
    assert [c.idx for c in kept] == [2, 4]
    assert all(c.span == (0, 0) for c in kept)
    assert (chunks[0].category, chunks[0].reason) == ("retake", "เทคเก่า → ใช้ท่อน #2 แทน")
    assert chunks[1].category == "filler"                 # filler ทิ้งเองโดยไม่ต้องถาม AI
    assert chunks[3].category == "off_script"


def test_apply_decisions_keeps_when_unsure():
    chunks = sample()
    bad = [{"idx": 0, "action": "drop", "category": "อะไรก็ไม่รู้", "reason": "x"},
           {"idx": "2", "action": "drop", "category": "retake"},   # idx ไม่ใช่ตัวเลข
           "ขยะ"]
    kept = apply_decisions(chunks, bad)
    assert [c.idx for c in kept] == [0, 2, 3, 4]           # ตอบผิดรูปแบบ/ไม่ตอบ → เก็บไว้
    assert chunks[2].reason == "AI ไม่ได้ตัดสินท่อนนี้ → เก็บไว้"


def test_long_retake_needs_evidence():
    """ท่อนยาวที่ AI บอกว่าเป็นเทคเก่า ต้องมีท่อนที่พูดซ้ำจริง; เศษคำสั้นเชื่อ AI ได้"""
    chunks = [chunk(0, 0, 3, "เรื่องให้เครดิตผมเห็นด้วยสุดใจครับ งั้นมาตามหาเจ้าของเดิมกัน"),
              chunk(1, 4, 5, "วัยที่นี่ชื่อ"),
              chunk(2, 6, 9, "เวทีนี้ชื่อ Consciencia ครับ คนออกแบบคือ Team Tomorrowland")]
    drop = lambda i, rb: {"idx": i, "action": "drop", "category": "retake",
                          "reason": "เทคเก่า", "replaced_by": rb}
    kept = apply_decisions(chunks, [drop(0, 2), drop(1, 2)])
    assert [c.idx for c in kept] == [0, 2]              # #0 ไม่ถูกพูดซ้ำใน #2 → เก็บ
    assert "ถูกพูดซ้ำแค่" in chunks[0].reason
    assert chunks[1].category == "retake"               # เศษคำสั้น → ทิ้งได้
    kept = apply_decisions(chunks, [drop(0, None)])
    assert 0 in [c.idx for c in kept]                   # ไม่บอกท่อนที่พูดแทน → เก็บ


@pytest.mark.parametrize("name", ["tomorrowland.llm_v1.json", "tomorrowland.llm_v2.json"])
def test_real_responses_never_drop_content(name):
    """คำตอบจริงของ AI (sonnet-5-5) ทั้ง 2 รอบอยากทิ้ง #4 ที่เป็นเนื้อหาจริง → ต้องถูกกันไว้"""
    chunks, _ = load_transcript(fixture("tomorrowland.asr.json"))
    decisions = json.load(open(fixture(name), encoding="utf-8"))["decisions"]
    apply_decisions(chunks, decisions)
    dropped = {c.idx for c in chunks if c.action == "drop"}
    assert 4 not in dropped
    assert dropped <= TL_SHOULD_DROP                    # ไม่ทิ้งเนื้อหาจริงเลย
    if name.endswith("v2.json"):
        assert dropped == TL_SHOULD_DROP                # prompt v2 + replaced_by: ตรงเฉลยทุกท่อน


def test_analyze_with_decisions_cuts_dropped_chunks():
    chunks, duration = load_transcript(fixture("tomorrowland.asr.json"))
    dropped = {0, 1, 2, 5, 6}
    decisions = [{"idx": c.idx, "action": "drop" if c.idx in dropped else "keep",
                  "category": "retake" if c.idx in dropped else "keep", "reason": "ทดสอบ"}
                 for c in chunks]
    res = analyze(chunks, duration, "", Params(), decisions=decisions)
    base = analyze(chunks, duration, "", Params())
    assert {c["idx"] for c in res["chunks"] if c["action"] == "drop"} >= dropped
    assert res["kept_seconds"] < base["kept_seconds"]
    texts = {s["text"] for s in res["timing"]["subtitles"]}
    assert not texts & {chunks[i].text.strip() for i in dropped}


def test_decide_takes_calls_once_then_uses_cache(tmp_path):
    cache = str(tmp_path / "x_llm.json")
    fake = FakeClient(DECISIONS)
    assert decide_takes(sample(), cache, "claude-opus-5-5", client=fake, log=lambda m: None) == DECISIONS
    kw = fake.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "เอ่อ" not in kw["messages"][0]["content"]

    decide_takes(sample(), cache, "claude-opus-5-5", client=fake, log=lambda m: None)
    assert len(fake.calls) == 1                             # รอบสองใช้ cache

    changed = sample()
    changed[4].text = "ทาแล้วผิวนุ่มขึ้น"
    decide_takes(changed, cache, "claude-opus-5-5", client=fake, log=lambda m: None)
    assert len(fake.calls) == 2                             # transcript เปลี่ยน → ถามใหม่


def test_decide_takes_model_from_env_and_no_fallback_for_haiku(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-haiku-5-5")
    fake = FakeClient(DECISIONS)
    decide_takes(sample(), str(tmp_path / "c.json"), client=fake, log=lambda m: None)
    assert fake.calls[0]["model"] == "claude-haiku-5-5"
    assert "fallbacks" not in fake.calls[0]


def test_decide_takes_missing_key_raises_llm_error(tmp_path):
    class NoKey(FakeClient):
        @contextmanager
        def _stream(self, **kw):
            raise TypeError('"Could not resolve authentication method. Expected one of api_key"')
            yield

    with pytest.raises(LLMError, match="API key"):
        decide_takes(sample(), str(tmp_path / "c.json"), "claude-opus-5-5",
                     client=NoKey(), log=lambda m: None)


def test_decide_takes_refusal_raises_and_does_not_cache(tmp_path):
    cache = tmp_path / "c.json"
    with pytest.raises(LLMError):
        decide_takes(sample(), str(cache), "claude-opus-5-5",
                     client=FakeClient(stop_reason="refusal"), log=lambda m: None)
    assert not cache.exists()


def words_of(start, *ws):
    """คำทีละคำ ห่างกัน 0.1 วิ (คำละ 0.3 วิ)"""
    out, t = [], start
    for w in ws:
        out.append([t, t + 0.3, w]); t += 0.4
    return out


def test_partial_retake_trims_tail_instead_of_dropping():
    """คลิปจริง (ไลฟ์ร้านอาหาร): "...ถึงร้านแล้วครับ ช่วงนี้มีโปร" แล้วท่อนหลังพูด "ช่วงนี้มีโปรโมชั่น" ใหม่
    → AI ทิ้งทั้งท่อน = เส้นทางไปร้านหาย; ต้องตัดเฉพาะท้ายตั้งแต่ "ช่วงนี้" """
    w0 = words_of(10.0, "ก็", "อยู่", "ด้าน", "ซ้าย", "ก็", "จะ", "ถึง", "ร้าน", "ของ", "เรา", "แล้ว",
                  "นะครับ", "ช่วงนี้", "เรา", "มี", "โปร", "มัน")
    c0 = Chunk(0, 9.9, 17.0, "".join(w[2] for w in w0), w0)
    w1 = words_of(20.0, "ช่วงนี้", "เรา", "มี", "โปรโมชั่น", "นะครับ")
    c1 = Chunk(1, 19.9, 22.0, "".join(w[2] for w in w1), w1)
    d = {"idx": 0, "action": "drop", "category": "retake", "reason": "เทคเก่า", "replaced_by": 1}
    kept = apply_decisions([c0, c1], [d])
    assert [c.idx for c in kept] == [0, 1]
    assert c0.category == "trimmed" and "ช่วงนี้" in c0.reason
    assert abs(c0.cut_end - (10.0 + 12 * 0.4 - 0.05)) < 1e-6      # กลางช่องว่างก่อน "ช่วงนี้"
    # พูดซ้ำเกือบทั้งท่อน → ทิ้งทั้งท่อนเหมือนเดิม
    c2 = Chunk(2, 30, 32, c1.text + "ครับ", words_of(30.0, *[w[2] for w in w1], "ครับ"))
    apply_decisions([c1, c2], [{**d, "idx": 1, "replaced_by": 2}])
    assert c1.action == "drop" and c1.category == "retake"


def test_trimmed_chunk_subtitle_only_kept_part():
    from cutzeed_worker.timing import kept_text
    w = words_of(0.0, "ก็", "อยู่", "ด้าน", "สาย", "ถึง", "ร้าน", "แล้ว", "ช่วงนี้", "มี", "โป")
    c = Chunk(0, 0, 5, "ก็อยู่ด้านสายถึงร้านแล้วช่วงนี้มีโป", w)
    apply_decisions([c], [])                          # เตรียม norm_words
    c.cut_end = 7 * 0.4 - 0.05                        # ตัดก่อน "ช่วงนี้"
    assert kept_text(c, c.text) == "ก็อยู่ด้านสายถึงร้านแล้ว"
    assert kept_text(c, "ก็อยู่ด้านซ้าย ถึงร้านแล้ว ช่วงนี้มีโปร") == "ก็อยู่ด้านซ้าย ถึงร้านแล้ว"   # ข้อความที่แก้แล้ว
    c.cut_end = None
    assert kept_text(c, c.text) == c.text


def test_call_json_reports_items_while_streaming():
    from contextlib import contextmanager
    from types import SimpleNamespace
    from cutzeed_worker.llm import _call_json
    text = '{"decisions": [{"idx": 0, "action": "keep"}, {"idx": 1, "action": "drop"}]}'

    class StreamClient:
        def __init__(self):
            self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

        @contextmanager
        def _stream(self, **kw):
            msg = SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                  content=[SimpleNamespace(type="text", text=text)],
                                  usage=SimpleNamespace(input_tokens=1, output_tokens=1))
            yield SimpleNamespace(text_stream=iter([text[i:i + 9] for i in range(0, len(text), 9)]),
                                  get_final_message=lambda: msg)
    got = []
    data, _, _ = _call_json("s", "u", {}, "claude-haiku-5-5", StreamClient(), lambda m: None, got.append)
    assert got == [0, 1, 2] and len(data["decisions"]) == 2


def test_unsure_decisions_kept_for_user_to_choose():
    """ไม่ชัวร์ → เก็บไว้ก่อน + บอกว่าอาจต้องตัด (ผู้ใช้เลือกเองใน editor); ชัวร์ → ทำไปเลย"""
    chunks = [chunk(0, 0, 2, "ซื้อหนึ่งแถมหนึ่งนะครับทุกเมนู"),
              chunk(1, 3, 4, "ไม่ใช่ๆ"),
              chunk(2, 5, 7, "กะเพราแดงหอมมากครับ เออยังไงอ่ะ"),
              chunk(3, 8, 10, "ซื้อหนึ่งลดสิบห้าเปอร์เซ็นต์นะครับ")]
    dec = [
        # AI อยากตัด แต่หลักฐานในข้อความไม่พอ (โปรใหม่ต่างจากเดิม) → ไม่ชัวร์
        {"idx": 0, "action": "drop", "category": "retake", "reason": "แก้เป็นโปรใหม่", "replaced_by": 3, "sure": True},
        {"idx": 1, "action": "drop", "category": "off_script", "reason": "พูดกับตัวเอง", "replaced_by": None, "sure": True},
        {"idx": 2, "action": "keep", "category": "keep", "reason": "ท้ายท่อนมีคำลังเล", "replaced_by": None, "sure": False},
        {"idx": 3, "action": "keep", "category": "keep", "reason": "", "replaced_by": None, "sure": True},
    ]
    kept = apply_decisions(chunks, dec)
    assert [c.idx for c in kept] == [0, 2, 3]
    assert (chunks[0].sure, chunks[0].suggest, chunks[0].action) == (False, "drop", "keep")
    assert "แก้เป็นโปรใหม่" in chunks[0].reason and "ถูกพูดซ้ำแค่" in chunks[0].reason
    assert (chunks[1].sure, chunks[1].action) == (True, "drop")            # ชัวร์ → ตัดเลย
    assert (chunks[2].sure, chunks[2].suggest) == (False, "keep")         # AI เอนไปทางเก็บ
    assert chunks[3].sure and chunks[3].suggest is None
    # AI บอกเองว่าไม่มั่นใจ แม้หลักฐานพอ → ไม่ตัด ให้ผู้ใช้เลือก
    apply_decisions(chunks, [{**dec[1], "sure": False}])
    assert (chunks[1].action, chunks[1].sure, chunks[1].suggest) == ("keep", False, "drop")   # AI เอนไปทางตัด


def test_full_override_restores_trimmed_tail():
    """editor "ดึงกลับ": ท่อนที่ระบบตัดท้าย → override "full" = เก็บทั้งท่อน"""
    from cutzeed_worker.pipeline import Params, analyze
    w0 = words_of(10.0, "ก็", "อยู่", "ด้าน", "ซ้าย", "ถึง", "ร้าน", "แล้ว", "ช่วงนี้", "เรา", "มี", "โปร", "มัน")
    w1 = words_of(20.0, "ช่วงนี้", "เรา", "มี", "โปรโมชั่น", "นะครับ")
    mk = lambda: [Chunk(0, 9.9, 15.0, "".join(w[2] for w in w0), w0),
                  Chunk(1, 19.9, 22.0, "".join(w[2] for w in w1), w1)]
    d = [{"idx": 0, "action": "drop", "category": "retake", "reason": "x", "replaced_by": 1, "sure": True}]
    res = analyze(mk(), 25.0, "", Params(), decisions=d)
    c0 = res["chunks"][0]
    assert c0["category"] == "trimmed" and c0["removed"]["tail_text"] == "ช่วงนี้เรามีโปรมัน"
    assert c0["removed"]["tail_sec"] > 1.5
    full = analyze(mk(), 25.0, "", Params(), overrides={"0": "full"}, decisions=d)
    assert full["kept_seconds"] > res["kept_seconds"] + 1.5
    assert full["chunks"][0]["removed"] == c0["removed"]      # ยังบอกได้ว่าระบบเคยตัดอะไร
    assert any("ช่วงนี้เรามีโปรมัน" in s["text"] for s in full["timing"]["subtitles"])
