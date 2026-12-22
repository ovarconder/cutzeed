"""editor server: ไม่โหลดโมเดล ไม่เรียก ffmpeg (แทน get_chunks/render ด้วยตัวปลอม)"""

import json
import shutil
import threading
import time
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from conftest import fixture
from cutzeed_worker.editor import server as s
from cutzeed_worker.pipeline import Params

PID = "abcdef123456"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """โปรเจกต์ใน DATA ชั่วคราว; ใช้ transcript + สคริปต์ Tomorrowland"""
    monkeypatch.setattr(s, "DATA", str(tmp_path))
    monkeypatch.setattr(s, "JOBS", {})
    monkeypatch.setattr(s, "CHUNKS", {})
    monkeypatch.setattr(s, "ENERGY", {})
    d = tmp_path / "projects" / PID
    (d / "exports").mkdir(parents=True)
    (d / "waveform.json").write_text("[]")
    (d / "energy.json").write_text("[]")
    shutil.copy(fixture("tomorrowland.asr.json"), d / "transcript.json")
    st = {"id": PID, "name": "tl", "created": 0, "media_file": "media.wav",
          "has_video": False,
          "script": open(fixture("tomorrowland.script.txt"), encoding="utf-8").read(),
          "params": asdict(Params()), "overrides": {}, "status": "ready", "error": None}
    (d / "state.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    return d


def wait_job(pid, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if s.JOBS[pid]["phase"] in ("done", "error"):
            return s.JOBS[pid]["phase"]
        time.sleep(0.02)
    raise TimeoutError


def test_param_change_during_transcription_reruns(project, monkeypatch):
    """เปลี่ยน noise_db ระหว่างถอดเสียง → ต้องถอดใหม่ด้วยค่าใหม่"""
    calls, gate = [], threading.Event()

    def fake_get_chunks(mp, cache, params, get_tr, retranscribe=False, progress=None, log=print,
                        stage=None):
        calls.append(params.noise_db)
        if len(calls) == 1:
            gate.wait(5)                  # ค้างไว้ระหว่าง "ถอดเสียง" รอบแรก
        return [], 10.0

    monkeypatch.setattr(s, "get_chunks", fake_get_chunks)
    s.start_job(PID)
    while not calls:
        time.sleep(0.01)
    assert s.reanalyze(PID, s.AnalyzeReq(params={"noise_db": -40})) == {"retranscribing": True}
    gate.set()
    assert wait_job(PID) == "done"
    assert calls == [-35, -40]
    assert s.load_state(PID)["status"] == "ready"


def test_export_uses_sent_overrides_for_render_and_timing(project, monkeypatch):
    """overrides ที่ยังไม่ได้ save → export ต้องใช้ชุดนี้ทั้งตอน render และตอนเขียนซับ"""
    rendered = {}
    monkeypatch.setattr(s, "render", lambda inp, out, iv, video: rendered.update(iv=iv))
    r = TestClient(s.app).post(f"/api/projects/{PID}/export",
                               json={"overrides": {"29": "keep"}, "audio_only": True})
    assert r.status_code == 200
    assert s.load_state(PID)["overrides"] == {"29": "keep"}

    exports = project / "exports"
    timing = json.loads(next(exports.glob("*_timing.json")).read_text(encoding="utf-8"))
    assert sum(e - b for b, e in rendered["iv"]) == pytest.approx(timing["total"], abs=1e-3)
    srt = next(exports.glob("*.srt")).read_text(encoding="utf-8")
    assert "แล้วจะให้ข้าดีที่ของด้วยจริงนี้" in srt     # ท่อน #29 ที่เพิ่งกดเก็บ


@pytest.fixture
def noscript(project):
    st = s.load_state(PID)
    st["script"] = ""
    s.save_state(PID, st)
    return project


def test_llm_button_uses_ai_decisions_then_cache(noscript, monkeypatch):
    from test_llm import FakeClient
    decisions = json.load(open(fixture("tomorrowland.llm_v2.json"), encoding="utf-8"))["decisions"]
    fake = FakeClient(decisions)
    real = s.decide_takes
    monkeypatch.setattr(s, "decide_takes",
                        lambda chunks, path, progress=None, **k:
                        real(chunks, path, client=fake, log=lambda m: None, progress=progress, **k))
    c = TestClient(s.app)

    before = c.get(f"/api/projects/{PID}").json()["analysis"]
    assert before["llm"]["used"] is False                  # เปิดโปรเจกต์เฉยๆ ไม่เรียก AI
    assert len(fake.calls) == 0

    s.save_state(PID, {**s.load_state(PID), "overrides": {"3": "drop"}})
    r = c.post(f"/api/projects/{PID}/llm")
    assert r.status_code == 200
    a = r.json()["analysis"]
    assert a["llm"]["used"] is True
    assert {x["idx"] for x in a["chunks"] if x["action"] == "drop"} == {0, 1, 2, 5, 6, 28, 29}
    assert r.json()["state"]["overrides"] == {}             # ผลใหม่ → ล้างที่แก้เอง

    again = c.get(f"/api/projects/{PID}").json()["analysis"]   # เปิดใหม่ → ใช้ cache
    assert again["llm"]["used"] is True and len(fake.calls) == 1


def test_llm_button_rejected_when_script_exists(project):
    r = TestClient(s.app).post(f"/api/projects/{PID}/llm")
    assert r.status_code == 400


def test_llm_button_error_message(noscript, monkeypatch):
    def boom(chunks, path, progress=None, **k):
        raise s.LLMError("ไม่พบ API key — ใส่ ANTHROPIC_API_KEY ใน .env")
    monkeypatch.setattr(s, "decide_takes", boom)
    r = TestClient(s.app).post(f"/api/projects/{PID}/llm")
    assert r.status_code == 502 and "API key" in r.json()["detail"]
    assert PID not in s.LLM_RUNNING                         # กดใหม่ได้


def test_export_timing_without_body(project):
    r = TestClient(s.app).post(f"/api/projects/{PID}/export_timing")
    assert r.status_code == 200
    assert {f["name"].rsplit("_", 1)[-1] for f in r.json()["files"]} >= {"timing.json"}


def test_llm_fix_button_then_manual_edit(noscript, monkeypatch):
    from test_llm_fix import FakeFixClient
    d = json.load(open(fixture("tomorrowland.llm_fix_v1.json"), encoding="utf-8"))
    fake = FakeFixClient(d["fixes"])
    real = s.fix_subtitles
    monkeypatch.setattr(s, "fix_subtitles", lambda chunks, ctx, path, progress=None, memory="":
                        real(chunks, ctx, path, client=fake, log=lambda m: None, memory=memory))
    c = TestClient(s.app)
    before = c.get(f"/api/projects/{PID}").json()["analysis"]
    assert before["llm"]["fixed"] is False and len(fake.calls) == 0   # เปิดเฉยๆ ไม่เรียก AI

    r = c.post(f"/api/projects/{PID}/llm_fix", json={"context": d["context"]})
    assert r.status_code == 200
    a = r.json()["analysis"]
    assert a["llm"]["fixed"] is True and a["llm"]["n_fixed"] > 10
    assert r.json()["state"]["context"] == d["context"].strip()
    ch6 = a["chunks"][6]
    assert ch6["text_fixed"] == "Consciencia ครับ" and ch6["sub_src"] == "ai"

    # แก้เองทับผลของ AI → ซับ/timing ใช้ข้อความที่แก้เอง
    r = c.put(f"/api/projects/{PID}/subtitle", json={"idx": 6, "text": "  เวที  Consciencia "})
    assert r.json()["chunk"]["text_fixed"] == "เวที Consciencia"
    assert r.json()["chunk"]["sub_src"] == "user"
    again = c.get(f"/api/projects/{PID}").json()["analysis"]          # เปิดใหม่ → ใช้ cache
    assert again["chunks"][6]["text_fixed"] == "เวที Consciencia" and len(fake.calls) == 1

    # ลบซับท่อนที่เก็บไว้ → ไม่มีในซับ; ยกเลิก → กลับไปใช้ผลของ AI
    kept = next(x for x in again["chunks"] if x["action"] == "keep" and x["idx"] != 6)
    n = len(again["timing"]["subtitles"])
    r = c.put(f"/api/projects/{PID}/subtitle", json={"idx": kept["idx"], "text": ""})
    assert len(r.json()["timing"]["subtitles"]) == n - 1
    r = c.put(f"/api/projects/{PID}/subtitle", json={"idx": 6, "text": None})
    assert r.json()["chunk"]["text_fixed"] == "Consciencia ครับ"


def test_subtitle_edit_rejected_with_script(project):
    c = TestClient(s.app)
    assert c.put(f"/api/projects/{PID}/subtitle", json={"idx": 0, "text": "x"}).status_code == 400
    assert c.post(f"/api/projects/{PID}/llm_fix", json={"context": ""}).status_code == 400


def test_job_view_reports_steps_and_eta(monkeypatch):
    """progress ละเอียด: ขั้นตอน, เสียงที่ถอดแล้ว, เวลาที่เหลือ (จากความเร็วที่ผ่านมา)"""
    now = [1000.0]
    monkeypatch.setattr(s.time, "time", lambda: now[0])
    job = {"phase": "transcribing", "log": [], "t0": 900.0, "step": "asr", "step_t": 990.0,
           "durs": [5.0, 5.0, 10.0, 20.0], "done": 2, "total": 4, "last": "ข้อความ"}
    v = s.job_view(job)
    assert (v["sec_done"], v["sec_total"], v["elapsed"]) == (10.0, 40.0, 100)
    assert v["eta"] == 30                     # 10 วิ ต่อเสียง 10 วิ → เหลือเสียง 30 วิ ≈ 30 วิ
    assert s.job_view({**job, "done": 1})["eta"] is None      # ข้อมูลน้อยไป ยังไม่เดา


def test_ai_status_while_running(noscript, monkeypatch):
    """ระหว่าง AI ทำงาน หน้าเว็บถาม /ai ได้: ขั้นตอน + ตอบไปกี่ท่อนจากทั้งหมด"""
    seen = []
    c = TestClient(s.app)

    def fake(chunks, path, progress=None, **k):
        progress(0, 20)
        seen.append(c.get(f"/api/projects/{PID}/ai").json())
        progress(7, 20)
        seen.append(c.get(f"/api/projects/{PID}/ai").json())
        return []
    monkeypatch.setattr(s, "decide_takes", fake)
    assert c.get(f"/api/projects/{PID}/ai").json() == {"running": False}
    assert c.post(f"/api/projects/{PID}/llm").status_code == 200
    assert (seen[0]["stage"], seen[0]["total"]) == ("thinking", 20)
    assert (seen[1]["stage"], seen[1]["done"], seen[1]["kind"]) == ("writing", 7, "takes")
    assert c.get(f"/api/projects/{PID}/ai").json() == {"running": False}   # จบแล้วล้าง


def test_unsure_subtitle_fix_is_a_suggestion(noscript, monkeypatch):
    from test_llm_fix import FakeFixClient
    fake = FakeFixClient([{"idx": 10, "text": "เปลี่ยนเป็นชื่ออื่นที่เดาเอา ครับ", "sure": False},
                          {"idx": 3, "sure": False, "text": "เลื่อนฟีดอยู่ดีๆ ก็เจอโพสต์นี้ครับ บอกว่าเวที "
                           "Tomorrowland ที่พัทยาเนี่ย ก็ปราสาทบายนแล้วคอมเมนต์ก็บอกว่า ช่วยให้เครดิตเจ้าของเดิมด้วย"}])
    real = s.fix_subtitles
    monkeypatch.setattr(s, "fix_subtitles", lambda chunks, ctx, path, progress=None, memory="":
                        real(chunks, ctx, path, client=fake, log=lambda m: None, memory=memory))
    c = TestClient(s.app)
    a = c.post(f"/api/projects/{PID}/llm_fix", json={"context": ""}).json()["analysis"]
    ch3 = a["chunks"][3]
    assert ch3["sub_suggest"] and ch3["text_fixed"] is None      # ยังใช้คำเดิม รอผู้ใช้เลือก
    assert a["llm"]["n_suggest"] >= 1
    r = c.put(f"/api/projects/{PID}/subtitle", json={"idx": 3, "text": ch3["sub_suggest"]}).json()
    assert r["chunk"]["sub_src"] == "user" and r["chunk"]["text_fixed"] == ch3["sub_suggest"]


def test_mobile_page_and_core_js_served(project):
    c = TestClient(s.app)
    for url in ("/", "/m"):                                  # หน้าหลักไฟล์เดียว (มือถือ + คอม), /m = ลิงก์เดิม
        r = c.get(url)
        assert r.status_code == 200 and "รอคุณเลือก" in r.text and "/core.js" in r.text
        assert r.headers["cache-control"] == "no-cache"      # อัปเดตแล้วมือถือได้หน้าใหม่ทันที
    js = c.get("/core.js")
    assert js.status_code == 200 and "intervals(" in js.text and "sourceTime(" in js.text
    assert js.headers["cache-control"] == "no-cache"
    adv = c.get("/advanced")                                 # โหมดละเอียด (หน้าเดิม)
    assert adv.status_code == 200 and "tlcanvas" in adv.text


def test_create_project_keeps_context(tmp_path, monkeypatch):
    """มือถือถามชื่อร้านตั้งแต่ตอนอัปโหลด → เก็บเป็นบริบทให้ AI แก้ซับ"""
    monkeypatch.setattr(s, "DATA", str(tmp_path))
    monkeypatch.setattr(s, "JOBS", {})
    (tmp_path / "projects").mkdir()
    monkeypatch.setattr(s, "start_job", lambda pid, retranscribe=False: None)
    monkeypatch.setattr(s, "has_video", lambda p: False)
    r = TestClient(s.app).post("/api/projects", files={"media": ("clip.m4a", b"x", "audio/mp4")},
                               data={"script": "", "context": " ร้านกะเพรานายหมู "})
    assert s.load_state(r.json()["id"])["context"] == "ร้านกะเพรานายหมู"


def test_word_fix_whole_clip_and_remembered(noscript):
    """แก้คำผิดทั้งคลิป: "ปราศาต" → "ปราสาท" ทุกจุด + จำไว้ (ไฟล์กลาง ใช้กับทุกคลิป) + ลบได้"""
    c = TestClient(s.app)
    before = c.get(f"/api/projects/{PID}").json()["analysis"]
    assert before["words"] == []
    r = c.post("/api/words", json={"from": "ปราศาต", "to": "ปราสาท"})
    assert r.json()["words"] == [{"from": "ปราศาต", "to": "ปราสาท"}]
    a = c.get(f"/api/projects/{PID}").json()["analysis"]
    ch3 = a["chunks"][3]
    assert "ปราสาทบายน" in ch3["sub_text"] and ch3["sub_src"] == "word"
    assert a["words"][0]["n"] >= 1
    assert any("ปราสาทบายน" in x["text"] for x in a["timing"]["subtitles"])
    assert c.post("/api/words", json={"from": "ก", "to": "x"}).status_code == 400   # สั้นไป
    c.post("/api/words/remove", json={"from": "ปราศาต"})
    assert "ปราศาต" in c.get(f"/api/projects/{PID}").json()["analysis"]["chunks"][3]["sub_text"]


def test_auto_ai_after_transcription(noscript, monkeypatch):
    """ไม่มีสคริปต์ + AUTO_AI → ถอดเสียงเสร็จแล้ว AI ตัดเทค + แก้ซับต่อเอง (ตามชื่อร้านที่ใส่ตอนอัปโหลด)"""
    st = s.load_state(PID)
    s.save_state(PID, {**st, "context": "ร้านทดสอบ", "status": "transcribing"})
    chunks = s.get_loaded_chunks(PID, st)
    s.CHUNKS.clear()
    monkeypatch.setattr(s, "get_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(s, "AUTO_AI", True)
    calls, gate = [], threading.Event()

    def fake_takes(ch, path, progress=None, **k):
        calls.append("takes")
        gate.wait(5)                                   # ค้างไว้ → ดูว่าหน้าเว็บยังเห็นเป็น "กำลังทำ"
    monkeypatch.setattr(s, "decide_takes", fake_takes)
    monkeypatch.setattr(s, "fix_subtitles",
                        lambda ch, ctx, path, progress=None, memory="": calls.append(("fix", ctx)))
    c = TestClient(s.app)
    s.start_job(PID)
    while not calls:
        time.sleep(0.01)
    j = c.get(f"/api/projects/{PID}").json()["job"]
    assert j["phase"] == "ai" and j["step"] == "ai_takes" and j["ai"]["kind"] == "takes"
    gate.set()
    assert wait_job(PID) == "done"
    assert calls == ["takes", ("fix", "ร้านทดสอบ")]
    assert c.get(f"/api/projects/{PID}").json()["job"] is None


def test_auto_ai_error_keeps_clip_usable(noscript, monkeypatch):
    st = s.load_state(PID)
    chunks = s.get_loaded_chunks(PID, st)
    monkeypatch.setattr(s, "get_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(s, "AUTO_AI", True)

    def boom(*a, **k):
        raise s.LLMError("ไม่พบ API key")
    monkeypatch.setattr(s, "decide_takes", boom)
    monkeypatch.setattr(s, "fix_subtitles", boom)
    s.start_job(PID)
    assert wait_job(PID) == "done"
    assert s.load_state(PID)["status"] == "ready"
    assert "ai_error" in s.JOBS[PID]


def test_no_auto_ai_with_script(project, monkeypatch):
    st = s.load_state(PID)
    chunks = s.get_loaded_chunks(PID, st)
    monkeypatch.setattr(s, "get_chunks", lambda *a, **k: chunks)
    monkeypatch.setattr(s, "AUTO_AI", True)
    monkeypatch.setattr(s, "decide_takes", lambda *a, **k: pytest.fail("ไม่ควรเรียก AI"))
    s.start_job(PID)
    assert wait_job(PID) == "done"


def test_accept_all_subtitle_suggestions_and_undo(noscript, monkeypatch):
    from test_llm_fix import FakeFixClient
    fake = FakeFixClient([{"idx": 3, "sure": False, "text": "เลื่อนฟีดอยู่ดีๆ ก็เจอโพสต์นี้ครับ บอกว่าเวที "
                           "Tomorrowland ที่พัทยาเนี่ย ก็ปราสาทบายนแล้วคอมเมนต์ก็บอกว่า ช่วยให้เครดิตเจ้าของเดิมด้วย"}])
    real = s.fix_subtitles
    monkeypatch.setattr(s, "fix_subtitles", lambda chunks, ctx, path, progress=None, memory="":
                        real(chunks, ctx, path, client=fake, log=lambda m: None, memory=memory))
    c = TestClient(s.app)
    a = c.post(f"/api/projects/{PID}/llm_fix", json={"context": ""}).json()["analysis"]
    sugg = {x["idx"]: x["sub_suggest"] for x in a["chunks"] if x["sub_suggest"]}
    assert sugg
    a = c.put(f"/api/projects/{PID}/subtitles", json={"edits": sugg}).json()["analysis"]
    for x in a["chunks"]:
        if x["idx"] in sugg:
            assert x["sub_src"] == "user" and x["text_fixed"] == sugg[x["idx"]]
    a = c.put(f"/api/projects/{PID}/subtitles",
              json={"edits": {i: None for i in sugg}}).json()["analysis"]       # เลิกทำ
    assert all(x["sub_src"] != "user" for x in a["chunks"])
    assert c.put(f"/api/projects/{PID}/subtitles", json={"edits": {999: "x"}}).status_code == 404


def test_clean_overrides_accepts_part_ids():
    assert s.clean_overrides({"3": "full", "15b": "drop", "15c": "keep", "15d": "full",
                              "x": "drop", "4": "maybe"}) == {"3": "full", "15b": "drop", "15c": "keep"}


def test_checked_segments_saved(project):
    c = TestClient(s.app)
    r = c.put(f"/api/projects/{PID}/checked", json={"checked": ["15b", "7", "7", "bad id", "3_27"]})
    assert r.json()["checked"] == ["15b", "3_27", "7"]
    assert c.get(f"/api/projects/{PID}").json()["state"]["checked"] == ["15b", "3_27", "7"]


def test_shop_learns_from_subtitle_edits_for_next_clip(noscript, monkeypatch):
    """แก้ซับคลิปแรก → ระบบจำคู่คำ → AI แก้ซับคลิปถัดไปได้รับคู่คำเป็นแนวทาง · สั่งลืมได้ · เลิกแก้ = ลืม"""
    from test_llm_fix import FakeFixClient
    from cutzeed_worker.learn import _tokens
    c = TestClient(s.app)
    chunks = s.get_loaded_chunks(PID, s.load_state(PID))[0]
    ch = next(x for x in chunks if len(x.text) > 20)
    wrong = next(t for t in _tokens(ch.text) if len(t) >= 3)
    r = c.put(f"/api/projects/{PID}/subtitle", json={"idx": ch.idx, "text": ch.text.replace(wrong, "คำทดสอบ", 1)})
    assert r.json()["learned"] == [[wrong, "คำทดสอบ"]]         # หน้าเว็บบอกร้านว่าจำอะไรไว้
    assert s.load_state(PID)["learned"][str(ch.idx)] == [[wrong, "คำทดสอบ"]]
    assert c.get("/api/memory").json()["memory"] == [{"from": wrong, "to": "คำทดสอบ", "n": 1}]

    # คลิปที่ 2 ของร้านเดียวกัน
    pid2 = "fedcba654321"
    shutil.copytree(noscript, noscript.parent / pid2)
    st2 = s.load_state(pid2)
    st2.update(id=pid2, sub_edits={}, learned={})
    s.save_state(pid2, st2)
    fake = FakeFixClient([])
    real = s.fix_subtitles
    monkeypatch.setattr(s, "fix_subtitles", lambda chunks, ctx, path, progress=None, memory="":
                        real(chunks, ctx, path, client=fake, log=lambda m: None, memory=memory))
    c.post(f"/api/projects/{pid2}/llm_fix", json={"context": ""})
    prompt = json.dumps(fake.calls[0]["messages"], ensure_ascii=False)
    assert f"{wrong} → คำทดสอบ" in prompt
    assert s.load_state(pid2)["memory"] == f"{wrong} → คำทดสอบ"
    assert c.get(f"/api/projects/{pid2}").json()["analysis"]["llm"]["fixed"] is True   # cache ใช้ได้

    # ร้านสั่งลืม / เลิกทำ
    assert c.post("/api/memory/forget", json={"from": wrong}).json()["memory"] == []
    assert len(c.post("/api/memory/restore", json={"from": wrong}).json()["memory"]) == 1
    # กลับไปใช้ซับเดิม → คู่คำของท่อนนั้นหายไปด้วย
    c.put(f"/api/projects/{PID}/subtitle", json={"idx": ch.idx, "text": None})
    assert c.get("/api/memory").json()["memory"] == []

    # คลิปที่แก้ซับไว้ก่อนมีระบบจำคำ (state ไม่มี "learned") → ยังนับคู่คำให้
    st = s.load_state(PID)
    st["sub_edits"] = {str(ch.idx): ch.text.replace(wrong, "คำทดสอบ", 1)}
    st.pop("learned")
    s.save_state(PID, st)
    assert c.get("/api/memory").json()["memory"] == [{"from": wrong, "to": "คำทดสอบ", "n": 1}]
    # แก้ท่อนอื่นเพิ่ม → คู่คำเดิมยังอยู่
    other = next(x for x in chunks if len(x.text) > 20 and x.idx != ch.idx)
    w2 = next(t for t in _tokens(other.text) if len(t) >= 3)
    c.put(f"/api/projects/{PID}/subtitle", json={"idx": other.idx, "text": other.text.replace(w2, "คำที่สอง", 1)})
    assert {m["to"] for m in c.get("/api/memory").json()["memory"]} == {"คำทดสอบ", "คำที่สอง"}


def test_learning_ignores_what_ai_already_fixed(noscript, monkeypatch):
    """จำเฉพาะคำที่ร้านแก้เอง — คำที่ AI แก้ไปแล้ว (ร้านเห็นเป็นซับอยู่แล้ว) ไม่ปนเข้ามาเป็นคู่คำยาวๆ"""
    from cutzeed_worker.learn import _tokens
    chunks = s.get_loaded_chunks(PID, s.load_state(PID))[0]
    ch = next(x for x in chunks if len([t for t in _tokens(x.text) if len(t) >= 3]) >= 4)
    toks = [t for t in _tokens(ch.text) if len(t) >= 3]
    ai_text = ch.text.replace(toks[0], "คำเอไอ", 1)
    monkeypatch.setattr(s, "cached_fixes", lambda *a, **k: [{"idx": ch.idx, "text": ai_text, "sure": True}])
    c = TestClient(s.app)
    r = c.put(f"/api/projects/{PID}/subtitle", json={"idx": ch.idx, "text": ai_text.replace(toks[-1], "คำร้าน", 1)})
    assert r.json()["learned"] == [[toks[-1], "คำร้าน"]]
