"""รวมขั้นตอน: ถอดเสียง (+cache) → วิเคราะห์ → รายงาน/ไฟล์เวลา"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .audio import SR, detect_speech, load_audio, probe_media
from .doubt import chunk_words
from .fcpxml import build_fcpxml
from .asr import transcribe_chunks
from .chunk import Chunk
from .llm_takes import apply_decisions
from .parts import part_cut_plan
from .script import Script
from .subtitles import merge_subtitles, wrap_subtitles
from .takes import coverage_warnings, prepare_chunk, select_takes
from .timing import build_intervals, durations_text, kept_text, kept_words, srt_text, timing_map

CACHE_VERSION = 1


@dataclass
class Params:
    noise_db: float = -35       # ระดับที่ถือว่าเงียบ (dB)
    min_silence: float = 0.35   # ความยาวเงียบขั้นต่ำที่ใช้แบ่งท่อน (วิ)
    min_score: float = 60       # คะแนนขั้นต่ำที่ถือว่าตรงสคริปต์
    pad: float = 0.12           # เผื่อหัว/ท้ายแต่ละท่อน (วิ)
    max_pause: float = 0.8      # ช่วงเงียบธรรมชาติที่ยอมเก็บไว้ (วิ)


def fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def load_transcript(path: str) -> tuple[list[Chunk], float]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return [Chunk.from_cache(c) for c in d["chunks"]], d["duration"]


def get_chunks(inp: str, cache_path: str, params: Params, get_transcriber,
               retranscribe: bool = False, progress=None, log=print, stage=None):
    """ถอดเสียง (หรือโหลดจาก cache) → (chunks, duration)
    get_transcriber: ฟังก์ชันที่คืน Transcriber (ให้ server cache โมเดลไว้ได้)
    stage(name, **info): แจ้งขั้นตอน (ให้หน้าเว็บแสดง progress) — audio, model (chunks, durs), asr"""
    stage = stage or (lambda name, **info: None)
    key = {"v": CACHE_VERSION, "mtime": os.path.getmtime(inp), "size": os.path.getsize(inp),
           "noise_db": float(params.noise_db), "min_silence": float(params.min_silence)}
    if not retranscribe and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("key") == key:
            log(f"[cache] ใช้ผลถอดเสียงเดิม {len(cache['chunks'])} ท่อน")
            return [Chunk.from_cache(c) for c in cache["chunks"]], cache["duration"]
    log("[1/3] โหลดเสียง + หาช่วงเงียบ")
    stage("audio")
    audio = load_audio(inp)
    duration = len(audio) / SR
    speech = detect_speech(inp, duration, params.noise_db, params.min_silence)
    log(f"      ได้ {len(speech)} ท่อน จากเสียงยาว {fmt(duration)}")
    if progress:
        progress(0, len(speech), "")
    stage("model", chunks=len(speech), durs=[round(e - s, 2) for s, e in speech])
    transcriber = get_transcriber()
    log("[2/3] ถอดเสียง")
    stage("asr")
    chunks = transcribe_chunks(audio, speech, transcriber, progress, log)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"key": key, "duration": duration,
                   "chunks": [c.to_cache() for c in chunks]}, f, ensure_ascii=False, indent=1)
    return chunks, duration


def analyze(chunks: list[Chunk], duration: float, script_text: str, params: Params,
            overrides: dict[str, str] | None = None,
            decisions: list[dict] | None = None,
            subtitle_text: dict[int, str] | None = None, energy=None) -> dict:
    """เทียบกับสคริปต์ + เลือกเทค → ผลสำหรับรายงาน/UI
    overrides: {"<idx>": "keep"|"drop"|"full"} ที่ผู้ใช้แก้เอง → ใช้กับ intervals/timing
               ("full" = เก็บทั้งท่อน ไม่ตัดท้าย/ไม่ตัด เอ่อ กลางท่อน — ดึงส่วนที่ระบบตัดกลับมา)
    decisions: ผลตัดสินของ AI (โหมดไม่มีสคริปต์) — None = ตัดแค่ filler
    subtitle_text: ข้อความซับที่ AI แก้คำผิดแล้ว {idx: ข้อความ} (โหมดไม่มีสคริปต์)
    energy: ระดับเสียงทั้งคลิป (parts.energy_db) ใช้แบ่งช่วงย่อย — ต้องเป็นค่าเดียวกับตอนให้ AI ตัดสิน
    overrides ของช่วงย่อย: {"15b": "keep"|"drop"} (รหัสช่วงย่อยจาก chunks[i]["parts"])"""
    script = Script.parse(script_text)
    if not script and decisions is not None:
        kept = apply_decisions(chunks, decisions, energy)
    else:
        kept = select_takes(chunks, script, params.min_score)
    warns = coverage_warnings(kept, script)

    ov = overrides or {}
    base = {c.idx: (c.speech_start, c.cut_end, list(c.inner_cuts)) for c in chunks}
    for c in chunks:                                     # ช่วงย่อยที่ AI ตัด
        apply_parts(c, {p.id for p in c.parts if p.state == "drop"})
    cut_info = {c.idx: removed_parts(c) for c in chunks}    # ส่วนที่ระบบตัด (ก่อนผู้ใช้ดึงกลับ)
    all_cut = set()
    for c in chunks:                                     # ที่ผู้ใช้แก้เอง: ทั้งท่อน / ทีละช่วงย่อย
        c.speech_start, c.cut_end, c.inner_cuts = base[c.idx][0], base[c.idx][1], list(base[c.idx][2])
        full = ov.get(str(c.idx)) == "full"
        if full:
            c.cut_end, c.inner_cuts = None, []
        drop = {p.id for p in c.parts
                if (ov.get(p.id) or ("keep" if full else p.state)) == "drop"}
        if not apply_parts(c, drop):
            all_cut.add(c.idx)
    keep_idx = {c.idx for c in chunks if (ov.get(str(c.idx)) or c.action) in ("keep", "full")}
    keep_idx -= all_cut                                  # ตัดทุกช่วงย่อย = ตัดทั้งท่อน
    final = [c for c in chunks if c.idx in keep_idx]
    intervals = build_intervals(final, duration, params.pad, params.max_pause)
    fixed = (subtitle_text or {}) if not script else {}
    timing = timing_map(chunks, script, intervals, params.pad, keep_idx if ov else None, fixed)

    out = []
    for c in chunks:
        words = chunk_words(c, kept_words(c) if c.idx in keep_idx else [False] * len(c.norm_words))
        ks = max(0.0, c.speech_start - params.pad)
        ke = min(duration, c.keep_end() + params.pad)
        out.append({"idx": c.idx, "start": c.start, "end": c.end, "text": c.text,
                    "score": c.score, "action": c.action, "category": c.category,
                    "reason": c.reason, "cut_end": c.cut_end,
                    "sure": c.sure, "suggest": c.suggest,
                    "inner_cuts": [list(x) for x in sorted(c.inner_cuts)],
                    "text_fixed": fixed.get(c.idx),
                    # ข้อความซับที่ใช้จริง (ไม่มีสคริปต์: ที่แก้แล้ว + ตัดส่วนที่ตัดท้ายออก)
                    "sub_text": None if script else kept_text(c, fixed.get(c.idx, c.text)).strip(),
                    "keep_start": round(ks, 3), "keep_end": round(ke, 3),
                    "full_end": round(min(duration, c.speech_end + params.pad), 3),
                    "removed": cut_info[c.idx],
                    "gone": c.idx in all_cut,          # ผู้ใช้ตัดทุกช่วงย่อย = ทั้งท่อนหายไป
                    "parts": [{**p.to_dict(), "state": ov.get(p.id) or p.state,
                               "doubt": max([w["doubt"] for w in words
                                             if p.start <= (w["s"] + w["e"]) / 2 < p.end] or [0])}
                              for p in c.parts],
                    # คำทีละคำ + ความน่าสงสัย (ความมั่นใจของตัวถอดเสียง) — ให้หน้าเว็บเน้นจุดที่ควรดู
                    "words": words})
    return {"duration": duration, "chunks": out, "intervals": intervals, "timing": timing,
            "warnings": warns, "sentences": script.sentences, "has_script": bool(script),
            "kept_seconds": round(sum(e - s for s, e in intervals), 2)}


def apply_parts(c: Chunk, drop: set[str]) -> bool:
    """ตัดช่วงย่อย drop ออกจากท่อน (เลื่อนจุดเริ่ม/จุดจบ หรือเพิ่มช่วงตัดกลางท่อน)
    → False ถ้าตัดหมดทุกช่วง (= ทั้งท่อนหายไป)"""
    if not c.parts or not drop:
        return True
    plan = part_cut_plan(c.parts, drop, c.speech_start, c.keep_end(), c.inner_cuts)
    if plan is None:
        return False
    lo, hi, inner = plan
    c.speech_start, c.inner_cuts = lo, inner
    if hi < c.keep_end() - 1e-6:
        c.cut_end = hi
    return True


def removed_parts(c: Chunk) -> dict | None:
    """ส่วนที่ระบบตัดออกจากท่อนที่เก็บไว้ (ให้ editor แสดง + ดึงกลับได้) — None = ไม่ได้ตัดอะไร"""
    if c.action != "keep" or (c.cut_end is None and not c.inner_cuts):
        return None
    tail = max(0.0, c.speech_end - c.cut_end) if c.cut_end is not None else 0.0
    kept = kept_text(c, c.text).strip()
    cut_text = c.text.strip()[len(kept):].strip() if c.text.strip().startswith(kept) else ""
    return {"tail_sec": round(tail, 2), "tail_text": cut_text if c.cut_end is not None else "",
            "inner": len(c.inner_cuts), "inner_sec": round(sum(e - s for s, e in c.inner_cuts), 2)}


def report_text(name: str, res: dict) -> str:
    chunks = res["chunks"]
    kept = sum(1 for c in chunks if c["action"] == "keep")
    lines = [f"ไฟล์: {name}",
             f"ความยาวเดิม {fmt(res['duration'])} → หลังตัด {fmt(res['kept_seconds'])}  "
             f"(ท่อนทั้งหมด {len(chunks)}, เก็บ {kept}, ทิ้ง {len(chunks) - kept})", ""]
    for c in chunks:
        mark = "✓" if c["action"] == "keep" else "✗"
        lines.append(f"{mark} #{c['idx']:03d} {fmt(c['start'])}-{fmt(c['end'])} "
                     f"[{c['score']:5.1f}] {c['text']}")
        if c.get("text_fixed"):
            lines.append(f"        ✎ ซับ: {c['text_fixed']}")
        if c["reason"]:
            lines.append(f"        └ {c['reason']}")
    if res["warnings"]:
        lines += ["", "⚠ วลีในสคริปต์ที่อาจตกหล่น (ครอบคลุม < 70%):"]
        lines += [f"   วลี {w['line']}: ({w['pct']}%) {w['text']}" for w in res["warnings"]]
    return "\n".join(lines)


def write_timing_files(p, tm: dict) -> list[str]:
    """เขียน _timing.json, .srt, _durations.txt (ถ้ามีเลขหน้า) — p(suffix) → path"""
    files = [p("_timing.json"), p(".srt")]
    with open(files[0], "w", encoding="utf-8") as f:
        json.dump(tm, f, ensure_ascii=False, indent=1)
    with open(files[1], "w", encoding="utf-8") as f:
        # การ์ดซับ (รวมวลีสั้น + ตัดบรรทัด + แบ่งเวลาตามเวลารายคำ) — timing.json เก่าไม่มี → คำนวณแบบสัดส่วน
        cards = tm.get("cards") or wrap_subtitles(merge_subtitles(tm["subtitles"]))
        f.write(srt_text(cards))
    if tm["scenes"]:
        files.append(p("_durations.txt"))
        with open(files[-1], "w", encoding="utf-8") as f:
            f.write(durations_text(tm))
    return files


def write_fcpxml(path: str, media_path: str, intervals, timing: dict, name: str) -> str:
    """เขียน .fcpxml (Final Cut Pro / DaVinci Resolve) — อ้างไฟล์ต้นฉบับตาม path เต็ม"""
    xml = build_fcpxml(probe_media(media_path), media_path, intervals, timing, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    return path


__all__ = ["Params", "write_fcpxml", "fmt", "get_chunks", "load_transcript", "analyze", "report_text",
           "write_timing_files", "prepare_chunk"]
