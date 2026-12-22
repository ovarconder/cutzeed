#!/usr/bin/env python3
"""
cutzeed-editor — หน้าแก้ไขแบบ local (ใช้เองบนเครื่อง)

  uv run --extra editor --extra mlx cutzeed-editor        # แล้วเปิด http://localhost:5555
  uv run ... cutzeed-editor --port 8000 --data ~/CutZeedLocal

โปรเจกต์เก็บไว้ที่ ~/CutZeed/projects/<id>/ (ค่าเริ่ม เปลี่ยนได้ด้วย --data)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import asdict

import anthropic
from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from ..asr import Transcriber
from ..audio import SR, has_video, load_audio, waveform_peaks
from ..chunk import Chunk
from ..llm import (LLMError, cached_decisions, cached_fixes, decide_takes, fix_subtitles,
                   friendly_error, model_name)
from ..learn import extract_pairs, memory_hint, shop_memory
from ..llm_fix import clean_words, split_fixes, subtitle_texts
from ..parts import energy_db
from ..pipeline import Params, analyze, get_chunks, write_fcpxml, write_timing_files
from ..render import render
from ..timing import kept_text

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DATA = os.path.expanduser("~/CutZeed")
BACKEND, MODEL = "auto", None
AUTO_AI = False                        # ถอดเสียงเสร็จ → ให้ AI ตัดเทค + แก้ซับต่อเองเลย (main() เปิด; test ปิดไว้ ไม่เรียก API จริง)

app = FastAPI(title="CutZeed Editor")

_transcriber = None
_transcriber_lock = threading.Lock()   # ถอดเสียงทีละโปรเจกต์ (โมเดลตัวเดียว)
_state_lock = threading.Lock()
_jobs_lock = threading.Lock()          # กันเริ่มงาน/จบงานชนกัน
JOBS: dict[str, dict] = {}             # สถานะงานที่กำลังถอดเสียง (อยู่ในหน่วยความจำ)
CHUNKS: dict[str, tuple] = {}          # cache chunks ที่โหลดแล้ว: id → (chunks, duration)
ENERGY: dict[str, list] = {}           # cache ระดับเสียง (ใช้แบ่งช่วงย่อย): id → [dB ทุก 10 ms]
LLM_RUNNING: set[str] = set()          # โปรเจกต์ที่กำลังให้ AI ตัดสินอยู่ (กันกดซ้ำ)
AI_PROGRESS: dict[str, dict] = {}      # ความคืบหน้าของ AI ที่กำลังทำ (ให้หน้าเว็บถามระหว่างรอ)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def get_transcriber():
    global _transcriber
    if _transcriber is None:
        _transcriber = Transcriber(BACKEND, MODEL)
    return _transcriber


def pdir(pid: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", pid):
        raise HTTPException(404, "ไม่พบโปรเจกต์")
    d = os.path.join(DATA, "projects", pid)
    if not os.path.isdir(d):
        raise HTTPException(404, "ไม่พบโปรเจกต์")
    return d


def load_state(pid: str) -> dict:
    with open(os.path.join(pdir(pid), "state.json"), encoding="utf-8") as f:
        return json.load(f)


def save_state(pid: str, st: dict):
    path = os.path.join(pdir(pid), "state.json")
    with _state_lock:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)


def media_path(pid: str, st: dict) -> str:
    return os.path.join(pdir(pid), st["media_file"])


def params_of(st: dict) -> Params:
    return Params(**st["params"])


def run_job(pid: str, retranscribe: bool):
    """ถอดเสียง (พื้นหลัง) แล้ววิเคราะห์
    ถ้าระหว่างถอดมีคนสั่งงานใหม่ (job["rerun"]) → ถอดใหม่อีกรอบด้วยค่าล่าสุด"""
    job = JOBS[pid]
    logs = job["log"]

    def log(msg):
        logs.append(msg)
        del logs[:-200]

    def progress(done, total, text):
        job["done"], job["total"] = done, total
        if text:
            job["last"] = text

    def stage(name, **info):
        job["step"], job["step_t"] = name, time.time()
        job.update(info)

    while True:
        result, error = None, None
        try:
            st = load_state(pid)
            mp = media_path(pid, st)
            wf = os.path.join(pdir(pid), "waveform.json")
            if not os.path.exists(wf):
                stage("waveform")
                log("สร้าง waveform")
                with open(wf, "w") as f:
                    json.dump(waveform_peaks(mp), f)
            get_energy(pid, st)
            job["phase"] = "waiting"
            with _transcriber_lock:
                job["phase"] = "transcribing"
                job["model_loaded"] = _transcriber is not None
                result = get_chunks(
                    mp, os.path.join(pdir(pid), "transcript.json"), params_of(st),
                    get_transcriber, retranscribe=retranscribe, progress=progress, log=log,
                    stage=stage)
        except Exception as e:
            traceback.print_exc()
            error = e

        with _jobs_lock:
            rerun = job.pop("rerun", None)
            if rerun is None:
                _finish_job(pid, job, result, error, retranscribe, log)
                break
        log("ค่าที่ใช้แบ่งท่อนเปลี่ยนระหว่างถอดเสียง → ถอดใหม่ด้วยค่าล่าสุด")
        retranscribe = rerun
        job["done"], job["total"], job["last"] = 0, 0, ""
        job["step"], job["durs"] = None, []
    if job["phase"] == "ai":
        auto_ai(pid, job, log, stage)


def wants_auto_ai(st: dict) -> bool:
    return AUTO_AI and not (st.get("script") or "").strip()


def auto_ai(pid: str, job: dict, log, stage):
    """หลังถอดเสียง (ไม่มีสคริปต์): AI หาช่วงพูดซ้ำ → AI แก้ซับตามชื่อร้านที่ใส่ตอนอัปโหลด
    ผู้ใช้ไม่ต้องกดปุ่มเอง · ผลเดิมอยู่ใน cache → ไม่เสียเงินซ้ำ · พลาด (เช่น ไม่มี key) → ยังใช้คลิปได้ กดเองทีหลัง"""
    try:
        chunks = CHUNKS[pid][0]
        context = load_state(pid).get("context") or ""
        memory = freeze_memory(pid)
        steps = (("ai_takes", "takes", lambda p: decide_takes(chunks, llm_path(pid), progress=p,
                                                               db=get_energy(pid))),
                 ("ai_fix", "fix", lambda p: fix_subtitles(chunks, context, fix_path(pid), progress=p,
                                                           memory=memory)))
        for name, kind, run in steps:
            stage(name)
            try:
                progress = ai_start(pid, kind, None)
            except HTTPException:                  # มีคนกดให้ AI ทำอยู่แล้ว
                continue
            try:
                run(progress)
            except Exception as e:
                traceback.print_exc()
                msg = friendly_error(e) or "AI ทำงานไม่สำเร็จ"
                job["ai_error"] = msg
                log(f"AI ({kind}): {msg}")
            finally:
                ai_end(pid)
    except Exception:                              # เช่น โปรเจกต์ถูกลบระหว่างทำ
        traceback.print_exc()
    job["phase"] = "done"


def _finish_job(pid: str, job: dict, result, error, retranscribe: bool, log):
    """บันทึกผลงานถอดเสียง (เรียกภายใต้ _jobs_lock)"""
    try:
        st = load_state(pid)
        if error is None:
            CHUNKS[pid] = result
            if retranscribe or st.get("status") != "ready":
                st["overrides"] = {}
                st["sub_edits"] = {}      # ท่อนถูกแบ่งใหม่ → เลขท่อนเดิมใช้ไม่ได้
                st["learned"] = {}
            st["status"], st["error"] = "ready", None
        else:
            st["status"], st["error"] = "error", str(error)
        save_state(pid, st)
    except Exception as e:                # เช่น โปรเจกต์ถูกลบไปแล้ว
        traceback.print_exc()
        error = error or e
    if error is not None:
        job["phase"] = "error"
    else:
        try:
            job["phase"] = "ai" if wants_auto_ai(load_state(pid)) else "done"
        except Exception:
            job["phase"] = "done"
    if error is not None:
        log(f"ผิดพลาด: {error}")


def start_job(pid: str, retranscribe=False):
    with _jobs_lock:
        job = JOBS.get(pid)
        if job and job["phase"] in ("waiting", "transcribing"):
            # มีงานค้างอยู่ → ให้งานนั้นถอดใหม่อีกรอบตอนจบ (ใช้ค่าล่าสุดจาก state.json)
            job["rerun"] = job.get("rerun", False) or retranscribe
            return
        JOBS[pid] = {"pid": pid, "phase": "waiting", "done": 0, "total": 0, "last": "", "log": [],
                     "t0": time.time(), "step": None, "step_t": time.time(), "durs": []}
        st = load_state(pid)
        st["status"] = "transcribing"
        save_state(pid, st)
    threading.Thread(target=run_job, args=(pid, retranscribe), daemon=True).start()


def job_view(job: dict) -> dict:
    """สถานะงานถอดเสียงสำหรับหน้าเว็บ: ขั้นตอน, เวลาที่ใช้, เสียงที่ถอดไปแล้ว, เวลาที่เหลือโดยประมาณ"""
    now = time.time()
    durs, done = job.get("durs") or [], job.get("done", 0)
    sec_done, sec_total = sum(durs[:done]), sum(durs)
    eta = None
    if job.get("step") == "asr" and done >= 2 and sec_done > 0:
        # คิดจากความเร็วถอดเสียงที่ผ่านมา (วินาทีที่ใช้ ต่อ วินาทีของเสียง)
        eta = round((now - job["step_t"]) / sec_done * (sec_total - sec_done))
    return {"phase": job["phase"], "step": job.get("step"), "done": done,
            "total": job.get("total", 0), "last": job.get("last", ""), "log": job["log"][-5:],
            "elapsed": round(now - job.get("t0", now)), "step_elapsed": round(now - job.get("step_t", now)),
            "model_loaded": job.get("model_loaded", False),
            "sec_done": round(sec_done, 1), "sec_total": round(sec_total, 1), "eta": eta,
            "ai": ai_status(job["pid"]) if job.get("pid") else None}


def get_loaded_chunks(pid: str, st: dict):
    if pid not in CHUNKS:
        tp = os.path.join(pdir(pid), "transcript.json")
        if not os.path.exists(tp):
            return None
        with open(tp, encoding="utf-8") as f:
            cache = json.load(f)
        CHUNKS[pid] = ([Chunk.from_cache(c) for c in cache["chunks"]], cache["duration"])
    return CHUNKS[pid]


def get_energy(pid: str, st: dict | None = None) -> list:
    """ระดับเสียงทั้งคลิป (ทุก 10 ms) — คำนวณครั้งแรกจากไฟล์ แล้วเก็บลง energy.json
    ต้องได้ค่าเดิมทุกครั้ง: ช่วงย่อยที่ส่งให้ AI กับที่ใช้ตัดจริงต้องตรงกัน"""
    if pid not in ENERGY:
        p = os.path.join(pdir(pid), "energy.json")
        try:
            with open(p) as f:
                ENERGY[pid] = json.load(f)
        except (OSError, ValueError):
            try:
                db = energy_db(load_audio(media_path(pid, st or load_state(pid))), SR)
            except Exception:                  # อ่านเสียงไม่ได้ → แบ่งช่วงย่อยจากข้อความอย่างเดียว
                traceback.print_exc()
                return []
            with open(p + ".tmp", "w") as f:
                json.dump(db, f)
            os.replace(p + ".tmp", p)
            ENERGY[pid] = db
    return ENERGY[pid]


def ai_start(pid: str, kind: str, total: int | None):
    """จองให้ AI ทำงานกับโปรเจกต์นี้ (กันกดซ้ำ) + เริ่มนับ progress → คืน progress callback"""
    with _jobs_lock:
        if pid in LLM_RUNNING:
            raise HTTPException(409, "AI กำลังทำงานกับโปรเจกต์นี้อยู่")
        LLM_RUNNING.add(pid)
        AI_PROGRESS[pid] = {"kind": kind, "t0": time.time(), "stage": "sending",
                            "done": 0, "total": total}

    def progress(done, total=None):
        p = AI_PROGRESS.get(pid)
        if p is not None:
            p["stage"] = "writing" if done else "thinking"
            p["done"] = done
            if total is not None:
                p["total"] = total
    return progress


def ai_end(pid: str):
    with _jobs_lock:
        LLM_RUNNING.discard(pid)
        AI_PROGRESS.pop(pid, None)


def llm_path(pid: str) -> str:
    return os.path.join(pdir(pid), "llm.json")


def words_path() -> str:
    return os.path.join(DATA, "words.json")


def load_words() -> list[dict]:
    """คำที่ผู้ใช้สั่งแก้ทั้งคลิป [{from, to}] — ใช้กับทุกคลิป (ร้านเดิมพูดชื่อเมนูเดิมซ้ำทุกคลิป)"""
    try:
        with open(words_path(), encoding="utf-8") as f:
            return clean_words(json.load(f))
    except (OSError, ValueError):
        return []


def save_words(words: list[dict]):
    with _state_lock:
        tmp = words_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(clean_words(words), f, ensure_ascii=False, indent=1)
        os.replace(tmp, words_path())


# ── จำคำที่ร้านแก้ (learn.py) ──────────────────────────────────────────────
# แต่ละคลิปเก็บคู่คำของตัวเองใน state["learned"] = {"<idx>": [[คำผิด, คำถูก], ...]}
# → แก้ซับกลับ/ลบคลิป = คู่คำของคลิปนั้นหายไปด้วย ไม่ค้างในความจำ
# คำที่ร้านสั่งให้ลืม → DATA/memory.json {"forgotten": [...]}

def memory_file() -> str:
    return os.path.join(DATA, "memory.json")


def load_forgotten() -> list[str]:
    try:
        with open(memory_file(), encoding="utf-8") as f:
            v = json.load(f).get("forgotten")
        return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []
    except (OSError, ValueError, AttributeError):
        return []


def save_forgotten(words: list[str]):
    with _state_lock:
        tmp = memory_file() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"forgotten": sorted(set(words))}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, memory_file())


def current_memory(exclude: str | None = None) -> list[dict]:
    """คู่คำที่ร้านเคยแก้ จากทุกคลิป (ยกเว้นคลิป exclude) + คำที่สั่งแก้ทั้งคลิป − คำที่สั่งให้ลืม"""
    per = []
    root = os.path.join(DATA, "projects")
    for pid in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if pid == exclude:
            continue
        try:
            with open(os.path.join(root, pid, "state.json"), encoding="utf-8") as f:
                st = json.load(f)
            per.append(st["learned"] if "learned" in st else learned_from_old_edits(pid, st))
        except (OSError, ValueError, HTTPException):
            continue
    return shop_memory(per, load_forgotten(), load_words())


def learned_from_old_edits(pid: str, st: dict) -> dict:
    """คลิปที่แก้ซับไว้ก่อนมีระบบจำคำ → คำนวณคู่คำจากที่แก้ไว้ (ไม่เขียนกลับ แค่อ่าน)"""
    if not st.get("sub_edits") or (st.get("script") or "").strip():
        return {}
    loaded = get_loaded_chunks(pid, st)
    if not loaded:
        return {}
    known = {c.idx for c in loaded[0]}
    tmp = {**st, "learned": {}}
    learn_edits(tmp, loaded[0], {int(k): v for k, v in st["sub_edits"].items()
                                 if k.isdigit() and int(k) in known}, pid)
    return tmp["learned"]


def freeze_memory(pid: str, refresh: bool = False) -> str:
    """แนวทางจากคลิปก่อนๆ ที่จะส่งให้ AI แก้ซับคลิปนี้ — จำไว้ใน state ครั้งแรก
    (ไม่เปลี่ยนตามคลิปอื่นทีหลัง ไม่งั้นผลแก้ซับที่ cache ไว้จะใช้ไม่ได้) · refresh = ผู้ใช้สั่ง AI แก้ใหม่เอง"""
    st = load_state(pid)
    if refresh or "memory" not in st:
        st["memory"] = memory_hint(current_memory(exclude=pid))
        save_state(pid, st)
    return st["memory"]


def system_subs(st: dict, chunks: list) -> dict[int, str]:
    """ซับที่ระบบทำให้ (ถอดเสียง → AI แก้ที่ชัวร์ → แก้คำทั้งคลิป) ก่อนร้านแก้เอง = สิ่งที่ร้านเห็นก่อนแก้"""
    context, memory = st.get("context") or "", st.get("memory") or ""
    fixes = cached_fixes(chunks, context, st["_fix_path"], memory=memory) if st.get("_fix_path") else None
    ai = split_fixes(chunks, fixes or [], context + "\n" + memory)[0]
    subs = subtitle_texts(chunks, ai, None, load_words())
    return {c.idx: subs.get(c.idx, c.text) for c in chunks}


def learn_edits(st: dict, chunks: list, edits: dict[int, str | None], pid: str):
    """ร้านแก้ซับ → จำคู่คำ (เทียบกับซับที่ระบบทำให้ = เฉพาะที่ร้านแก้เอง ไม่ปนกับที่ AI แก้ไปแล้ว)
    กลับไปใช้ของเดิม = ลืมคู่คำของท่อนนั้น"""
    base = system_subs({**st, "_fix_path": fix_path(pid)}, chunks)
    # คลิปที่แก้ไว้ก่อนมีระบบจำคำ → เริ่มจากคู่คำของที่แก้ไว้เดิม (ไม่งั้นแก้เพิ่มครั้งเดียว ของเดิมหายหมด)
    learned = dict(st["learned"]) if "learned" in st else learned_from_old_edits(pid, st)
    for idx, text in edits.items():
        pairs = extract_pairs(base[idx], text) if text else []
        if pairs:
            learned[str(idx)] = pairs
        else:
            learned.pop(str(idx), None)
    st["learned"] = learned


def fix_path(pid: str) -> str:
    return os.path.join(pdir(pid), "llm_fix.json")


def analysis_for(pid: str, st: dict) -> dict:
    """วิเคราะห์ตามค่าปัจจุบัน + ที่ผู้ใช้แก้เอง (overrides, sub_edits)
    ไม่มีสคริปต์ → ใช้ผลตัดสินเทค/แก้ซับของ AI จาก cache เท่านั้น (ไม่เรียก API เอง)"""
    loaded = get_loaded_chunks(pid, st)
    if not loaded:
        raise HTTPException(409, "ยังถอดเสียงไม่เสร็จ")
    chunks, duration = loaded
    decisions, ai, suggest, subs, fixes, by_word = None, {}, {}, {}, None, set()
    words = load_words()
    context, memory = st.get("context") or "", st.get("memory") or ""
    if not (st["script"] or "").strip():
        decisions = cached_decisions(chunks, llm_path(pid), db=get_energy(pid, st))
        fixes = cached_fixes(chunks, context, fix_path(pid), memory=memory)
        ai, suggest = split_fixes(chunks, fixes or [], context + "\n" + memory)   # ชัวร์ใช้เลย / ไม่ชัวร์ให้ผู้ใช้เลือก
        subs = subtitle_texts(chunks, ai, st.get("sub_edits"), words)
        no_words = subtitle_texts(chunks, ai, st.get("sub_edits"))
        by_word = {i for i, t in subs.items() if t != no_words.get(i)}     # ท่อนที่แก้ด้วย "แก้คำทั้งคลิป"
    res = analyze(chunks, duration, st["script"], params_of(st), st.get("overrides") or {},
                  decisions=decisions, subtitle_text=subs,
                  energy=get_energy(pid, st) if decisions is not None else None)
    edits = st.get("sub_edits") or {}
    by_idx = {c.idx: c for c in chunks}
    for c in res["chunks"]:            # ซับท่อนนี้มาจากไหน: แก้เอง / AI / ถอดเสียง
        c["sub_src"] = ("user" if str(c["idx"]) in edits and c["text_fixed"] is not None
                        else "word" if c["idx"] in by_word else "ai" if c["idx"] in ai else None)
        s = suggest.get(c["idx"])          # คำแก้ที่ AI ไม่ชัวร์ (ยังใช้คำเดิมจนกว่าผู้ใช้เลือก)
        c["sub_suggest"] = kept_text(by_idx[c["idx"]], s).strip() if s else None   # ท่อนที่ตัดท้าย → เฉพาะส่วนที่เก็บ
    res["llm"] = {"model": model_name(), "used": decisions is not None,
                  "fixed": fixes is not None, "n_fixed": len(ai), "n_suggest": len(suggest),
                  "context": context}
    # คำที่แก้ไว้ + เจอในคลิปนี้กี่ท่อน (นับจากข้อความถอดเสียง/ที่ AI แก้ ก่อนแทนคำ)
    base = {c.idx: ai.get(c.idx, c.text) for c in chunks}
    res["words"] = [{**w, "n": sum(1 for t in base.values() if w["from"] in t)} for w in words]
    return res


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------

NO_CACHE = {"Cache-Control": "no-cache"}   # อัปเดตโปรแกรมแล้ว มือถือต้องได้หน้า/สคริปต์ใหม่ทันที (ไม่ใช้ของเก่าที่จำไว้)


def page(name: str) -> HTMLResponse:
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return HTMLResponse(f.read(), headers=NO_CACHE)


@app.get("/", response_class=HTMLResponse)
def index():
    """หน้าหลัก (มือถือ + คอม ไฟล์เดียว จัดหน้าตามความกว้างจอ)"""
    return page("app.html")


@app.get("/advanced", response_class=HTMLResponse)
def advanced():
    """โหมดละเอียด: transcript ทั้งหมด, timeline, ปรับค่าการตัด, แก้สคริปต์ (สำหรับคนตัดต่อเป็น/ทดสอบเอนจิน)"""
    return page("advanced.html")


@app.get("/m", response_class=HTMLResponse)
def mobile():
    """ลิงก์เดิมของหน้ามือถือ → หน้าหลัก"""
    return page("app.html")


@app.get("/core.js")
def core_js():
    return FileResponse(os.path.join(HERE, "core.js"), media_type="text/javascript", headers=NO_CACHE)


@app.get("/api/projects")
def list_projects():
    root = os.path.join(DATA, "projects")
    out = []
    for pid in os.listdir(root):
        try:
            st = load_state(pid)
        except Exception:
            continue
        out.append({"id": pid, "name": st["name"], "created": st["created"],
                    "status": st["status"]})
    out.sort(key=lambda x: x["created"], reverse=True)
    return out


@app.post("/api/projects")
def create_project(media: UploadFile = File(...), script: str = Form(""), context: str = Form("")):
    """context: ชื่อร้าน/สินค้า/เมนู (ช่วยให้ AI แก้ซับสะกดถูก — ถามตั้งแต่ตอนอัปโหลด)"""
    pid = uuid.uuid4().hex[:12]
    d = os.path.join(DATA, "projects", pid)
    os.makedirs(os.path.join(d, "exports"))
    ext = os.path.splitext(media.filename or "")[1].lower() or ".bin"
    fname = "media" + ext
    with open(os.path.join(d, fname), "wb") as f:
        shutil.copyfileobj(media.file, f, 1024 * 1024)
    mp = os.path.join(d, fname)
    st = {"id": pid, "name": os.path.splitext(media.filename or "untitled")[0],
          "created": time.time(), "media_file": fname, "has_video": has_video(mp),
          "script": script, "context": context.strip()[:4000],
          "params": asdict(Params()), "overrides": {},
          "status": "new", "error": None}
    with open(os.path.join(d, "state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    start_job(pid)
    return {"id": pid}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    st = load_state(pid)
    job = JOBS.get(pid)
    res = {"state": st, "job": None, "analysis": None}
    if job and job["phase"] in ("waiting", "transcribing", "ai"):
        res["job"] = job_view(job)
    elif st["status"] == "transcribing" and not job:
        start_job(pid)                    # server ถูกปิดกลางคัน → เริ่มใหม่ (ใช้ cache ถ้ามี)
        res["job"] = job_view(JOBS[pid])
    elif st["status"] == "ready":
        if get_loaded_chunks(pid, st):
            res["analysis"] = analysis_for(pid, st)
    return res


class AnalyzeReq(BaseModel):
    params: dict | None = None
    script: str | None = None


@app.post("/api/projects/{pid}/analyze")
def reanalyze(pid: str, req: AnalyzeReq):
    st = load_state(pid)
    old = Params(**st["params"])
    if req.params:
        st["params"] = asdict(Params(**{**st["params"], **req.params}))
    if req.script is not None:
        st["script"] = req.script
    new = Params(**st["params"])
    st["overrides"] = {}
    save_state(pid, st)
    # ค่าที่ใช้แบ่งท่อนเปลี่ยน → ต้องถอดเสียงใหม่
    if (new.noise_db, new.min_silence) != (old.noise_db, old.min_silence):
        CHUNKS.pop(pid, None)
        start_job(pid)
        return {"retranscribing": True}
    return get_project(pid)


@app.post("/api/projects/{pid}/llm")
def llm_decide(pid: str):
    """ไม่มีสคริปต์: ให้ AI ตัดสินเทคซ้ำ (เรียก API จริง ใช้เวลาสักครู่) → ล้าง overrides"""
    st = load_state(pid)
    if (st["script"] or "").strip():
        raise HTTPException(400, "โปรเจกต์นี้มีสคริปต์แล้ว ไม่ต้องใช้ AI")
    loaded = get_loaded_chunks(pid, st)
    if not loaded:
        raise HTTPException(409, "ยังถอดเสียงไม่เสร็จ")
    progress = ai_start(pid, "takes", None)
    try:
        decide_takes(loaded[0], llm_path(pid), progress=progress, db=get_energy(pid, st))
    except (LLMError, anthropic.AnthropicError) as e:
        raise HTTPException(502, friendly_error(e))
    finally:
        ai_end(pid)
    st = load_state(pid)
    st["overrides"] = {}
    save_state(pid, st)
    return get_project(pid)


class FixReq(BaseModel):
    context: str = ""


@app.post("/api/projects/{pid}/llm_fix")
def llm_fix(pid: str, req: FixReq):
    """ไม่มีสคริปต์: ให้ AI แก้คำผิดในซับตามบริบท (เรียก API จริง) — ที่ผู้ใช้แก้ซับเองยังอยู่"""
    st = load_state(pid)
    if (st["script"] or "").strip():
        raise HTTPException(400, "โปรเจกต์นี้มีสคริปต์แล้ว ซับใช้ข้อความจากสคริปต์")
    loaded = get_loaded_chunks(pid, st)
    if not loaded:
        raise HTTPException(409, "ยังถอดเสียงไม่เสร็จ")
    context = req.context.strip()[:4000]
    st["context"] = context
    save_state(pid, st)
    memory = freeze_memory(pid, refresh=True)
    progress = ai_start(pid, "fix", None)
    try:
        fix_subtitles(loaded[0], context, fix_path(pid), progress=progress, memory=memory)
    except (LLMError, anthropic.AnthropicError) as e:
        raise HTTPException(502, friendly_error(e))
    finally:
        ai_end(pid)
    return get_project(pid)


class SubtitleReq(BaseModel):
    idx: int
    text: str | None = None     # None = กลับไปใช้ซับของ AI/ถอดเสียง, "" = ไม่แสดงซับท่อนนี้


@app.put("/api/projects/{pid}/subtitle")
def set_subtitle(pid: str, req: SubtitleReq):
    """แก้ข้อความซับของท่อนเอง (โหมดไม่มีสคริปต์)"""
    st = load_state(pid)
    if (st["script"] or "").strip():
        raise HTTPException(400, "โปรเจกต์นี้มีสคริปต์ — แก้ข้อความที่สคริปต์แทน")
    loaded = get_loaded_chunks(pid, st)
    if not loaded or not any(c.idx == req.idx for c in loaded[0]):
        raise HTTPException(404, "ไม่พบท่อนนี้")
    edits = dict(st.get("sub_edits") or {})
    if req.text is None:
        edits.pop(str(req.idx), None)
    else:
        edits[str(req.idx)] = " ".join(req.text.split())[:500]
    st["sub_edits"] = edits
    before = (st.get("learned") or {}).get(str(req.idx), [])
    learn_edits(st, loaded[0], {req.idx: edits.get(str(req.idx))}, pid)
    save_state(pid, st)
    res = analysis_for(pid, st)
    return {"chunk": next(c for c in res["chunks"] if c["idx"] == req.idx),
            "timing": res["timing"],
            # คู่คำที่เพิ่งจำจากการแก้ครั้งนี้ (หน้าเว็บบอกร้าน) — ไม่นับที่เคยจำจากประโยคนี้แล้ว
            "learned": [p for p in st["learned"].get(str(req.idx), []) if p not in before]}


class CheckedReq(BaseModel):
    checked: list[str]             # รหัสช่วงที่ผู้ใช้ดูแล้วว่าถูก ("15b" ช่วงย่อย, "7" ทั้งท่อน)


@app.put("/api/projects/{pid}/checked")
def set_checked(pid: str, req: CheckedReq):
    """ช่วงที่ผู้ใช้ดูแล้ว (ไม่ต้องเตือนให้เช็กอีก) — เช่น ช่วงที่มีคำน่าสงสัยแต่จริงๆ ถูกแล้ว"""
    st = load_state(pid)
    st["checked"] = sorted({x for x in req.checked if re.fullmatch(r"\d+([a-z]|_\d+)?", x)})[:2000]
    save_state(pid, st)
    return {"ok": True, "checked": st["checked"]}


class SubtitlesReq(BaseModel):
    edits: dict[int, str | None]   # {idx: ข้อความ | None} — ใช้กับ "ใช้คำที่ AI แก้ทุกจุด" และเลิกทำ


@app.put("/api/projects/{pid}/subtitles")
def set_subtitles(pid: str, req: SubtitlesReq):
    """แก้ซับหลายท่อนในครั้งเดียว (เหมือน PUT /subtitle ทีละท่อน)"""
    st = load_state(pid)
    if (st["script"] or "").strip():
        raise HTTPException(400, "โปรเจกต์นี้มีสคริปต์ — แก้ข้อความที่สคริปต์แทน")
    loaded = get_loaded_chunks(pid, st)
    if not loaded:
        raise HTTPException(409, "ยังถอดเสียงไม่เสร็จ")
    known = {c.idx for c in loaded[0]}
    edits = dict(st.get("sub_edits") or {})
    for idx, text in req.edits.items():
        if idx not in known:
            raise HTTPException(404, "ไม่พบท่อนนี้")
        if text is None:
            edits.pop(str(idx), None)
        else:
            edits[str(idx)] = " ".join(text.split())[:500]
    st["sub_edits"] = edits
    learn_edits(st, loaded[0], {i: edits.get(str(i)) for i in req.edits}, pid)
    save_state(pid, st)
    return get_project(pid)


@app.get("/api/projects/{pid}/ai")
def ai_status(pid: str):
    """ความคืบหน้าของ AI (หน้าเว็บถามทุกครึ่งวินาทีระหว่างรอ)"""
    p = AI_PROGRESS.get(pid)
    if p is None:
        return {"running": False}
    return {"running": True, "kind": p["kind"], "stage": p["stage"], "done": p["done"],
            "total": p["total"], "elapsed": round(time.time() - p["t0"], 1)}


class WordReq(BaseModel):
    from_: str = Field(alias="from")
    to: str = ""


@app.post("/api/words")
def add_word(req: WordReq):
    """แก้คำผิดทั้งคลิป เช่น "กระเภา" → "กะเพรา" (จำไว้ใช้กับทุกคลิป)"""
    a = " ".join(req.from_.split())
    if len(a) < 2:
        raise HTTPException(400, "คำที่จะแก้สั้นเกินไป พิมพ์อย่างน้อย 2 ตัวอักษรนะครับ")
    save_words(load_words() + [{"from": a, "to": req.to}])
    return {"words": load_words()}


@app.post("/api/words/remove")
def remove_word(req: WordReq):
    save_words([w for w in load_words() if w["from"] != " ".join(req.from_.split())])
    return {"words": load_words()}


@app.get("/api/memory")
def get_memory():
    """คำที่ระบบจำได้จากที่ร้านแก้ซับ (ใช้ช่วย AI แก้ซับคลิปถัดไป)"""
    return {"memory": current_memory()}


class ForgetReq(BaseModel):
    from_: str = Field(alias="from")


@app.post("/api/memory/forget")
def forget_memory(req: ForgetReq):
    """ระบบจำผิด → ร้านสั่งให้ลืมคำนี้ (คลิปใหม่จะไม่ส่งคำนี้ให้ AI อีก)"""
    save_forgotten(load_forgotten() + [" ".join(req.from_.split())])
    return {"memory": current_memory()}


@app.post("/api/memory/restore")
def restore_memory(req: ForgetReq):
    """เลิกทำ "ลืมคำนี้" """
    save_forgotten([w for w in load_forgotten() if w != " ".join(req.from_.split())])
    return {"memory": current_memory()}


@app.post("/api/projects/{pid}/retranscribe")
def retranscribe(pid: str):
    CHUNKS.pop(pid, None)
    start_job(pid, retranscribe=True)
    return {"ok": True}


class OverridesReq(BaseModel):
    overrides: dict[str, str]


@app.put("/api/projects/{pid}/overrides")
def set_overrides(pid: str, req: OverridesReq):
    st = load_state(pid)
    st["overrides"] = clean_overrides(req.overrides)
    save_state(pid, st)
    return {"ok": True, "timing": analysis_for(pid, st)["timing"]}


@app.get("/api/projects/{pid}/media")
def get_media(pid: str):
    st = load_state(pid)
    return FileResponse(media_path(pid, st))


@app.get("/api/projects/{pid}/waveform")
def get_waveform(pid: str):
    p = os.path.join(pdir(pid), "waveform.json")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return json.load(f)


class ExportReq(BaseModel):
    overrides: dict[str, str] | None = None   # ที่แก้เองล่าสุดจากหน้าเว็บ (None = ใช้ที่บันทึกไว้)
    audio_only: bool = False


def clean_overrides(ov: dict[str, str]) -> dict[str, str]:
    """{"<idx>": keep/drop/full} ทั้งท่อน · {"<idx><a-z>": keep/drop} ทีละช่วงย่อย"""
    out = {}
    for k, v in ov.items():
        if k.isdigit() and v in ("keep", "drop", "full"):
            out[k] = v
        elif re.fullmatch(r"\d+([a-z]|_\d+)", k) and v in ("keep", "drop"):
            out[k] = v
    return out


def state_with_overrides(pid: str, overrides: dict[str, str] | None) -> dict:
    """โหลด state; ถ้าหน้าเว็บส่ง overrides มา → บันทึกก่อน (กันกรณียังไม่ได้ save)"""
    st = load_state(pid)
    if overrides is not None:
        st["overrides"] = clean_overrides(overrides)
        save_state(pid, st)
    return st


@app.post("/api/projects/{pid}/export")
def export(pid: str, req: ExportReq):
    st = state_with_overrides(pid, req.overrides)
    # ช่วงที่ render กับ timing/ซับ มาจากผลวิเคราะห์ชุดเดียวกัน → ตรงกันเสมอ
    res = analysis_for(pid, st)
    if not res["intervals"]:
        raise HTTPException(400, "ไม่มีช่วงที่เก็บไว้")
    video = st["has_video"] and not req.audio_only
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^\w\- ]", "", st["name"]).strip() or "export"
    fname = f"{safe}_cut_{stamp}.{'mp4' if video else 'wav'}"
    out = os.path.join(pdir(pid), "exports", fname)
    try:
        render(media_path(pid, st), out, res["intervals"], video)
    except Exception as e:
        raise HTTPException(500, str(e))
    files = [out] + write_timing(pid, st, res, f"{safe}_cut_{stamp}")
    return {"file": fname, "url": f"/api/projects/{pid}/exports/{fname}", "path": out,
            "files": [{"name": os.path.basename(f), "url": f"/api/projects/{pid}/exports/{os.path.basename(f)}"}
                      for f in files]}


def write_timing(pid: str, st: dict, res: dict, base: str) -> list[str]:
    """ไฟล์เวลา + ซับ + FCPXML (timeline สำหรับ Final Cut Pro / DaVinci Resolve)"""
    d = os.path.join(pdir(pid), "exports")
    files = write_timing_files(lambda suf: os.path.join(d, base + suf), res["timing"])
    if res["intervals"]:
        try:
            files.append(write_fcpxml(os.path.join(d, base + ".fcpxml"), media_path(pid, st),
                                      res["intervals"], res["timing"], st["name"]))
        except (RuntimeError, ValueError):
            traceback.print_exc()          # FCPXML พังไม่ควรทำให้ export ทั้งหมดล้ม
    return files


class ExportTimingReq(BaseModel):
    overrides: dict[str, str] | None = None


@app.post("/api/projects/{pid}/export_timing")
def export_timing(pid: str, req: ExportTimingReq | None = None):
    st = state_with_overrides(pid, req.overrides if req else None)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^\w\- ]", "", st["name"]).strip() or "export"
    files = write_timing(pid, st, analysis_for(pid, st), f"{safe}_{stamp}")
    return {"dir": os.path.join(pdir(pid), "exports"),
            "files": [{"name": os.path.basename(f), "url": f"/api/projects/{pid}/exports/{os.path.basename(f)}"}
                      for f in files]}


@app.get("/api/projects/{pid}/exports/{fname}")
def download(pid: str, fname: str):
    p = os.path.join(pdir(pid), "exports", os.path.basename(fname))
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, filename=os.path.basename(p))


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    d = pdir(pid)
    if JOBS.get(pid, {}).get("phase") in ("waiting", "transcribing"):
        raise HTTPException(409, "กำลังถอดเสียงอยู่ ลบไม่ได้")
    CHUNKS.pop(pid, None)
    ENERGY.pop(pid, None)
    shutil.rmtree(d)
    return {"ok": True}


# ----------------------------------------------------------------------------

def main():
    global DATA, BACKEND, MODEL, AUTO_AI
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--data", default=DATA, help="โฟลเดอร์เก็บโปรเจกต์")
    ap.add_argument("--backend", choices=["auto", "mlx", "faster"], default="auto")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-auto-ai", action="store_true",
                    help="ไม่ให้ AI ทำต่ออัตโนมัติหลังถอดเสียง (กดปุ่มเองในหน้าเว็บ)")
    ap.add_argument("--lan", action="store_true",
                    help="ให้โทรศัพท์ใน Wi-Fi เดียวกันเปิดได้ (ไม่มีรหัสผ่าน — ใช้ใน Wi-Fi บ้าน/ร้านเท่านั้น)")
    args = ap.parse_args()
    load_dotenv(find_dotenv(usecwd=True))     # ANTHROPIC_API_KEY / LLM_MODEL จาก .env
    DATA, BACKEND, MODEL = os.path.expanduser(args.data), args.backend, args.model
    AUTO_AI = not args.no_auto_ai
    os.makedirs(os.path.join(DATA, "projects"), exist_ok=True)
    url = f"http://localhost:{args.port}"
    print(f"CutZeed Editor → {url}   (โปรเจกต์เก็บที่ {DATA})")
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    if args.lan:
        print(f"เปิดบนโทรศัพท์ (Wi-Fi เดียวกัน): http://{lan_ip()}:{args.port}")
        print("⚠ ใครก็ได้ใน Wi-Fi นี้เปิดได้ (ไม่มีรหัสผ่าน) — อย่าใช้ใน Wi-Fi สาธารณะ")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    import uvicorn
    uvicorn.run(app, host=host, port=args.port, log_level="warning")


def lan_ip() -> str:
    """IP ของเครื่องในวง Wi-Fi (ไม่ได้ส่งข้อมูลออกไปจริง — UDP connect แค่ให้ระบบเลือก interface)"""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    main()
