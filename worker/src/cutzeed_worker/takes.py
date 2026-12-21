"""จับคู่ท่อนเสียงกับสคริปต์ + เลือกเทค (pure — ไม่เรียก ffmpeg/โมเดล)"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
from rapidfuzz import fuzz

from .chunk import Chunk
from .fillers import apply_mid_fillers
from .restarts import apply_restarts
from .script import Script, norm
from .words import group_words

FILLERS = {"เอ่อ", "เออ", "อ่า", "อ้า", "อืม", "อึม", "เอิ่ม", "อ่ะ", "เอ้อ", "อา"}
FILLER_REASON = "เสียง filler (เอ่อ/อ่า) หรือว่าง"


def prepare_chunk(c: Chunk, script: Script | None = None):
    """ตัด filler หัว/ท้ายท่อน, สร้างข้อความ normalize และเวลาของแต่ละตัวอักษร"""
    n = script.norm if script is not None else norm
    c.speech_start, c.speech_end = c.start, c.end
    # Whisper หั่นคำอังกฤษ/ตัวเลขเป็นชิ้น (" Cons","ci","encia") → รวมกลับเป็นคำเดียว
    merged = []
    for t in c.words:
        ws, we, w = t[:3]
        p = t[3] if len(t) > 3 else None
        if (merged and not w.startswith(" ") and re.match(r"[A-Za-z0-9,.']", w)
                and re.search(r"[A-Za-z0-9,.']$", merged[-1][2])):
            last = merged[-1]
            merged[-1] = [last[0], we, last[2] + w,
                          None if p is None or last[3] is None else min(p, last[3])]
        else:
            merged.append([ws, we, w, p])
    # Whisper ส่งภาษาไทยมาเป็นเศษตัวอักษร → รวมเป็นคำ (จุดตัดกลางท่อน/ตัด filler ต้องลงที่รอยต่อคำ)
    words = [w for w in group_words(merged) if n(w[2])]
    if words:
        lo, hi = 0, len(words)
        while lo < hi and n(words[lo][2]) in FILLERS:
            lo += 1
        while hi > lo and n(words[hi - 1][2]) in FILLERS:
            hi -= 1
        if 0 < lo < hi:
            c.speech_start = max(c.start, words[lo][0])
        if hi < len(words) and lo < hi:
            c.speech_end = min(c.end, words[hi - 1][1])
        # เวลารายตัวอักษรคิดจากเศษของ Whisper (ละเอียดกว่าเฉลี่ยทั้งคำ) เฉพาะเศษที่อยู่ในช่วงคำที่เก็บ
        t0, t1 = (words[lo][0], words[hi - 1][1]) if lo < hi else (0.0, -1.0)  # ว่าง = มีแต่ filler
        chars, times = [], []
        for ws, we, w, _ in merged:
            wn = n(w)
            if not wn or not (t0 - 1e-3 <= (ws + we) / 2 <= t1 + 1e-3):
                continue
            for k, ch in enumerate(wn):
                chars.append(ch)
                times.append(ws + (we - ws) * k / max(1, len(wn)))
        c.norm_text, c.char_times = "".join(chars), times
        c.norm_words = [(ws, we, n(w)) for ws, we, w, _ in words[lo:hi]]
        c.raw_words = [w for _, _, w, _ in words[lo:hi]]
        c.word_conf = [p for *_, p in words[lo:hi]]
    else:
        c.norm_words, c.raw_words, c.word_conf = [], [], []
        c.norm_text = "" if n(c.text) in FILLERS else n(c.text)
        k = max(1, len(c.norm_text))
        c.char_times = [c.start + (c.end - c.start) * i / k for i in range(len(c.norm_text))]


def refine_span(chunk_norm: str, script_norm: str, s: int, e: int) -> tuple[int, int]:
    """ขยับขอบ span ให้ตรงกับส่วนที่ match จริง"""
    margin = max(5, (e - s) // 4)
    lo, hi = max(0, s - margin), min(len(script_norm), e + margin)
    sm = SequenceMatcher(None, chunk_norm, script_norm[lo:hi], autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
    if not blocks:
        return s, e
    rs, re_ = lo + blocks[0].b, lo + blocks[-1].b + blocks[-1].size
    return (rs, re_) if re_ > rs else (s, e)


def align(chunk_norm: str, script_norm: str, lo: int, hi: int):
    """หาตำแหน่งที่ตรงที่สุดในช่วง [lo, hi) ของสคริปต์ → (score 0-100, span|None)"""
    window = script_norm[lo:hi]
    if not chunk_norm or not window:
        return 0.0, None
    if len(chunk_norm) >= len(window):
        return fuzz.ratio(chunk_norm, window), (lo, hi)
    r = fuzz.partial_ratio_alignment(chunk_norm, window)
    if r is None:
        return 0.0, None
    return r.score, refine_span(chunk_norm, script_norm, lo + r.dest_start, lo + r.dest_end)


def script_pos_to_time(c: Chunk, script_norm: str, pos: int) -> float:
    """ตำแหน่งในสคริปต์ (ที่อยู่ใน span ของท่อน c) → เวลา"""
    s, e = c.span
    rel = pos - s
    sm = SequenceMatcher(None, c.norm_text, script_norm[s:e], autojunk=False)
    idx = None
    for b in sm.get_matching_blocks():
        if b.size and b.b <= rel < b.b + b.size:
            idx = b.a + (rel - b.b)
            break
        if b.b >= rel:
            idx = b.a
            break
    if idx is None or not c.char_times:
        frac = min(1.0, max(0.0, rel / max(1, e - s)))
        return c.speech_start + (c.speech_end - c.speech_start) * frac
    return c.char_times[min(idx, len(c.char_times) - 1)]


def select_takes(chunks: list[Chunk], script: Script, min_score: float,
                 tol: int = 8) -> list[Chunk]:
    """ตั้ง action/category/reason ให้ทุกท่อน → คืนรายการท่อนที่เก็บ (เรียงตาม idx)"""
    for c in chunks:
        c.reset()
    kept: list[Chunk] = []
    if not script:
        # ไม่มีสคริปต์: ตัดแค่ filler (ช่วงเงียบถูกตัดตอนรวมช่วงอยู่แล้ว)
        for c in chunks:
            prepare_chunk(c, script)
            if not c.norm_text:
                c.action, c.category, c.reason = "drop", "filler", FILLER_REASON
            else:
                c.span = (0, 0)
                apply_mid_fillers(c)
                kept.append(c)
        return kept

    sn, cursor = script.norm_text, 0
    for c in chunks:
        prepare_chunk(c, script)
        if not c.norm_text:
            c.action, c.category, c.reason = "drop", "filler", FILLER_REASON
            continue
        n = len(c.norm_text)
        if n < 12:
            # ท่อนสั้น (เช่น "งั้น") match ผิดที่ได้ง่าย → หาเฉพาะข้างหน้าใกล้ๆ
            score, span = align(c.norm_text, sn, max(0, cursor - tol),
                                min(len(sn), cursor + 3 * n + 40))
        else:
            score, span = align(c.norm_text, sn, max(0, cursor - 400),
                                min(len(sn), cursor + 3 * n + 200))
            if score < min_score + 10:
                fs, fspan = align(c.norm_text, sn, 0, len(sn))
                if fs > score + 10:
                    score, span = fs, fspan
        c.score = round(score, 1)
        if span is None or score < min_score:
            c.action, c.category = "drop", "off_script"
            c.reason = f"ไม่ตรงกับสคริปต์ (score {c.score})"
            continue

        s, e = span
        for ss in script.starts:            # snap เข้าหาต้นวลีถ้าใกล้
            if abs(ss - s) <= 6:
                s = ss
                break
        c.span = (s, e)

        if kept and s < kept[-1].span[1] - tol:
            # ย้อนกลับไปพูดซ้ำ = เทคใหม่
            while kept and kept[-1].span[0] >= s - tol:
                k = kept.pop()
                k.action, k.category, k.reason = "drop", "retake", f"เทคเก่า → ใช้ท่อน #{c.idx} แทน"
            if kept and kept[-1].span[1] > s + tol:
                k = kept[-1]
                t = script_pos_to_time(k, sn, s)
                if t - k.speech_start < 0.3:
                    kept.pop()
                    k.action, k.category, k.reason = "drop", "retake", f"เทคเก่า → ใช้ท่อน #{c.idx} แทน"
                else:
                    k.cut_end, k.category = t, "trimmed"
                    k.reason = f"ตัดท้ายที่ {t:.2f}s (พูดใหม่ในท่อน #{c.idx})"
                    k.span = (k.span[0], s)
        kept.append(c)
        cursor = e

    # ด้นสด: ไม่ตรงสคริปต์ แต่อยู่ตรงช่องว่างของสคริปต์ระหว่าง 2 ท่อนที่เก็บ → เก็บ
    for c in chunks:
        if c.category != "off_script":
            continue
        prev = max((k for k in kept if k.idx < c.idx), key=lambda k: k.idx, default=None)
        nxt = min((k for k in kept if k.idx > c.idx), key=lambda k: k.idx, default=None)
        if prev is None or nxt is None:
            continue
        gs, ge = prev.span[1], nxt.span[0]
        if ge - gs < max(4, 0.4 * len(c.norm_text)):
            continue
        r = fuzz.ratio(c.norm_text, sn[gs:ge])
        if r >= 35:
            c.action, c.category, c.span, c.score = "keep", "adlib", (gs, ge), round(r, 1)
            c.reason = "พูดไม่ตรงสคริปต์ แต่อยู่ตรงช่วงที่ขาด → เก็บไว้ (ด้นสด)"
            kept.append(c)
    # เทคเสียที่พูดใหม่ทันทีโดยไม่หยุด (อยู่ในท่อนเดียวกัน)
    for c in kept:
        if c.category != "adlib":
            apply_restarts(c, sn)
        apply_mid_fillers(c, sn)                 # เอ่อ/อ่า กลางท่อน
    kept.sort(key=lambda k: k.idx)
    return kept


def coverage_warnings(kept: list[Chunk], script: Script) -> list[dict]:
    """วลีในสคริปต์ที่ท่อนที่เก็บไว้ครอบคลุมไม่ถึง 70% → อาจตกหล่น"""
    sn = script.norm_text
    covered = np.zeros(len(sn), bool)
    for c in kept:
        covered[c.span[0]:c.span[1]] = True
    warns = []
    for i, ss in enumerate(script.starts):
        se = script.starts[i + 1] if i + 1 < len(script.starts) else len(sn)
        if se > ss and covered[ss:se].mean() < 0.7:
            warns.append({"line": i + 1, "pct": round(float(covered[ss:se].mean()) * 100),
                          "text": script.sentences[i]})
    return warns
