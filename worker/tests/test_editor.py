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
    d = tmp_path / "projects" / PID
    (d / "exports").mkdir(parents=True)
    (d / "waveform.json").write_text("[]")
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

    def fake_get_chunks(mp, cache, params, get_tr, retranscribe=False, progress=None, log=print):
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


def test_export_timing_without_body(project):
    r = TestClient(s.app).post(f"/api/projects/{PID}/export_timing")
    assert r.status_code == 200
    assert {f["name"].rsplit("_", 1)[-1] for f in r.json()["files"]} >= {"timing.json"}
