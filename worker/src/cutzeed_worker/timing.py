"""ช่วงที่เก็บ, เวลาของแต่ละหน้า/จุด "/" ในคลิปที่ตัดแล้ว, ซับ (pure)"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .chunk import Chunk
from .script import Script, norm
from .subtitles import _tokens, merge_subtitles, wrap_subtitles
from .takes import script_pos_to_time


def build_intervals(kept: list[Chunk], duration: float, pad: float, max_pause: float):
    """ท่อนที่เก็บ → ช่วงเวลา [(s, e)] ในต้นฉบับ
    เผื่อหัว/ท้าย pad; ท่อนที่ติดกัน (idx ต่อกัน) และเงียบ ≤ max_pause รวมเป็นช่วงเดียว"""
    iv = []
    for c in kept:
        # ช่วงที่ตัดกลางท่อน (inner_cuts) แบ่งท่อนเป็นชิ้น; ไม่เผื่อ pad เข้าไปในช่วงที่ตัด
        bounds = [max(0.0, c.speech_start - pad)]
        for cs, ce in sorted(c.inner_cuts):
            bounds += [cs, ce]
        bounds.append(min(duration, c.keep_end() + pad))
        for s, e in zip(bounds[::2], bounds[1::2]):
            if e > s:
                iv.append([s, e, c.idx])
    iv.sort()
    merged = []
    for s, e, idx in iv:
        if merged:
            ps, pe, pidx = merged[-1]
            if s <= pe or (idx == pidx + 1 and s - pe <= max_pause):
                merged[-1] = [ps, max(pe, e), idx]
                continue
        merged.append([s, e, idx])
    return [(round(s, 3), round(e, 3)) for s, e, _ in merged]


def to_edited(t: float, intervals) -> float:
    """เวลาในต้นฉบับ → เวลาในคลิปที่ตัดแล้ว (ถ้าอยู่ในส่วนที่ตัด จะเลื่อนไปต้นช่วงถัดไป)"""
    acc = 0.0
    for s, e in intervals:
        if t >= e:
            acc += e - s
        else:
            if t > s:
                acc += t - s
            break
    return round(acc, 3)


def script_pos_time(pos: int, kept: list[Chunk], script_norm: str, pad: float,
                    lead: float = 0.08) -> float | None:
    """ตำแหน่งในสคริปต์ → เวลาในต้นฉบับ (ใช้เฉพาะท่อนที่เก็บไว้)"""
    # ตรงกับต้นท่อนพอดี (เช่น "/" ที่คนพากย์หยุดหายใจ) → ใช้จุดเริ่มพูดของท่อนนั้น
    near = [c for c in kept if abs(c.span[0] - pos) <= 3 and c.category != "adlib"]
    if near:
        c = min(near, key=lambda k: (abs(k.span[0] - pos), -(k.span[1] - k.span[0])))
        return max(c.speech_start - pad, c.speech_start - lead)
    for c in kept:
        s, e = c.span
        if s <= pos < max(e, s + 1):
            if c.category == "adlib" or pos <= s + 2:
                t = c.speech_start
            else:
                t = script_pos_to_time(c, script_norm, pos)
            return max(c.speech_start - pad, t - lead)
    nxt = [c for c in kept if c.span[0] >= pos]      # อยู่ในช่วงที่ไม่ได้พูด → ใช้ท่อนถัดไป
    if nxt:
        c = min(nxt, key=lambda k: k.span[0])
        return max(0.0, c.speech_start - pad)
    return None


def kept_words(c: Chunk) -> list[bool]:
    """คำไหนของท่อน (norm_words) อยู่ในส่วนที่เก็บ — ไม่โดนตัดหัว/ท้าย/ตัดกลางท่อน"""
    # ขอบท่อนจาก silencedetect อาจตัดหางคำแรก/คำสุดท้ายนิดหน่อย → นับเฉพาะที่ถูกตัดจริง
    lo = c.speech_start if c.norm_words and c.speech_start > c.norm_words[0][1] else float("-inf")
    hi = c.cut_end if c.cut_end is not None else float("inf")
    out = []
    for ws, we, _ in c.norm_words:
        mid = (ws + we) / 2
        out.append(lo - 1e-3 <= mid < hi and not any(s <= mid < e for s, e in c.inner_cuts))
    return out


def kept_text(c: Chunk, text: str) -> str:
    """ข้อความซับของท่อนที่ถูกตัดบางส่วน (ตัดท้าย / ตัดช่วงย่อย / ตัดกลางท่อน) → เฉพาะส่วนที่เก็บ
    จับคู่ตัวอักษรของข้อความ (ASR หรือที่แก้แล้ว) กับคำที่พูด แล้วเก็บคำของข้อความที่ตรงกับส่วนที่เก็บ
    (ตัวอักษรที่จับคู่ไม่ได้ เช่น คำที่ AI แก้ หรือ เอ่อ ท้ายท่อน → ตามตัวก่อนหน้า)"""
    if not c.norm_words:
        return text
    mask = kept_words(c)
    if all(mask):
        return text
    spoken = "".join(w for _, _, w in c.norm_words)
    flags = [m for (_, _, w), m in zip(c.norm_words, mask) for _ in w]
    toks = _tokens(text)
    owner, written = [], ""                  # ตัวอักษร normalize ของข้อความ → อยู่ใน token ไหน
    for i, t in enumerate(toks):
        n = norm(t)
        written += n
        owner += [i] * len(n)
    if not written or not flags:
        return text
    where = [None] * len(written)            # ตัวอักษรของข้อความ → ตัวอักษรที่พูด
    for blk in SequenceMatcher(None, written, spoken, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            where[blk.a + k] = blk.b + k
    last = next((x for x in where if x is not None), None)
    if last is None:                         # ข้อความต่างจากที่พูดทั้งหมด → เทียบตามสัดส่วน
        where = [int(i * len(flags) / len(written)) for i in range(len(written))]
    votes = [[0, 0] for _ in toks]
    for i, x in enumerate(where):
        last = x if x is not None else last
        votes[owner[i]][flags[min(last, len(flags) - 1)]] += 1
    out, keep = [], True
    for t, (no, yes) in zip(toks, votes):
        if no or yes:
            keep = yes >= no
        if keep:
            out.append(t)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def timing_map(chunks: list[Chunk], script: Script, intervals, pad: float,
               keep_idx: set[int] | None = None,
               subtitle_text: dict[int, str] | None = None) -> dict:
    """เวลาเริ่ม/ความยาวของแต่ละหน้า + จุด "/" + ซับ (ในเวลาของคลิปที่ตัดแล้ว)
    keep_idx: ท่อนที่เก็บจริง (รวมที่ผู้ใช้แก้เอง) — None = ใช้ผลของระบบ
    subtitle_text: ข้อความซับที่แก้แล้ว {idx: ข้อความ} (โหมดไม่มีสคริปต์)"""
    fixed = subtitle_text or {}
    kept = [c for c in chunks if c.span is not None and
            ((c.idx in keep_idx) if keep_idx is not None else c.action == "keep")]
    kept.sort(key=lambda c: c.span[0])
    total = round(sum(e - s for s, e in intervals), 3)
    out = {"total": total, "scenes": [], "beats": [], "subtitles": []}
    if not script:
        for c in sorted(kept, key=lambda c: c.idx):
            a, b = to_edited(c.speech_start, intervals), to_edited(c.keep_end(), intervals)
            text = kept_text(c, fixed.get(c.idx, c.text)).strip()
            if b > a and text:                    # ข้อความว่าง (ผู้ใช้ลบซับ) → ไม่แสดง
                out["subtitles"].append({"start": a, "end": b, "text": text, "_k": ("c", c.idx)})
        return _with_cards(out, chunks, script, kept, intervals, pad)

    sn = script.norm_text
    for m in script.marks:
        t = script_pos_time(m["pos"], kept, sn, pad)
        if t is None:
            continue
        item = {"label": m["label"], "orig": round(t, 3), "time": to_edited(t, intervals)}
        if m["kind"] == "scene":
            out["scenes"].append(item)
        else:
            item["scene"] = m["scene"]
            out["beats"].append(item)
    if out["scenes"]:
        out["scenes"][0]["time"] = 0.0           # หน้าแรกเริ่มที่ 0 เสมอ
    for i, sc in enumerate(out["scenes"]):
        end = out["scenes"][i + 1]["time"] if i + 1 < len(out["scenes"]) else total
        sc["end"], sc["duration"] = end, round(end - sc["time"], 3)

    # ซับ: ใช้ข้อความจากสคริปต์ (สะกดถูก) ทีละวลี
    times = []
    for ss in script.starts:
        t = script_pos_time(ss, kept, sn, pad, lead=0.0)
        times.append(None if t is None else to_edited(t, intervals))
    for i, text in enumerate(script.sentences):
        if times[i] is None:
            continue
        nxt = next((x for x in times[i + 1:] if x is not None and x > times[i]), total)
        clean = re.sub(r"\s*/\s*", " ", text).strip()
        line = script.phrase_lines[i] if i < len(script.phrase_lines) else None
        out["subtitles"].append({"start": times[i], "end": min(nxt, times[i] + 6), "text": clean,
                                 "line": line,        # บรรทัดในสคริปต์ (ใช้รวมวลีเป็นการ์ดซับ)
                                 "_k": ("s", i)})

    # ท่อนนอกสคริปต์ที่ผู้ใช้กดเก็บเอง (ไม่มี span) → ใช้ข้อความจาก ASR
    if keep_idx is not None:
        for c in chunks:
            if c.idx in keep_idx and c.span is None and c.text.strip():
                a, b = to_edited(c.speech_start, intervals), to_edited(c.keep_end(), intervals)
                if b > a:
                    out["subtitles"].append({"start": a, "end": b, "text": c.text.strip(),
                                             "_k": ("c", c.idx)})
        out["subtitles"].sort(key=lambda x: x["start"])
        for x, y in zip(out["subtitles"], out["subtitles"][1:]):
            x["end"] = min(x["end"], y["start"])         # กันซับทับกัน
    return _with_cards(out, chunks, script, kept, intervals, pad)


def _with_cards(out: dict, chunks: list[Chunk], script: Script, kept: list[Chunk],
                intervals, pad: float) -> dict:
    """เพิ่ม out["cards"]: ซับพร้อมใช้ (รวมวลีสั้น + ตัดบรรทัด) — วลียาวที่ต้องแยกการ์ด
    แบ่งเวลาที่จุดเริ่มพูดคำแรกของการ์ดถัดไป (เวลารายคำจาก Whisper)"""
    by_idx = {c.idx: c for c in chunks}

    def time_at(sub: dict, prefix: str) -> float | None:
        kind, x = sub.get("_k") or (None, None)
        if kind == "s":                       # วลีจากสคริปต์: ตำแหน่งในสคริปต์ → เวลา
            pos = script.starts[x] + len(script.norm(prefix))
            t = script_pos_time(pos, kept, script.norm_text, pad, lead=0.0)
        elif kind == "c":                     # ข้อความของท่อน (ASR/ที่แก้แล้ว): เทียบสัดส่วนในท่อน
            ct = by_idx[x].char_times
            full = len(norm(sub["text"]))
            if not ct or not full:
                return None
            t = ct[min(len(ct) - 1, round(len(norm(prefix)) / full * len(ct)))]
        else:
            return None
        return None if t is None else to_edited(t, intervals)

    out["cards"] = wrap_subtitles(merge_subtitles(out["subtitles"]), time_at=time_at)
    for sub in out["subtitles"]:
        sub.pop("_k", None)
    return out


def srt_text(subs: list[dict]) -> str:
    def ts(t):
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return "\n".join(f"{i}\n{ts(x['start'])} --> {ts(x['end'])}\n{x['text']}\n"
                     for i, x in enumerate(subs, 1))


def durations_text(tm: dict) -> str:
    """รูปแบบสำหรับ render ภาพนิ่งทีละหน้า:  <หน้า> <วินาที>"""
    return "".join(f"{sc['label'].zfill(2) if sc['label'].isdigit() else sc['label']} "
                   f"{sc['duration']:.3f}\n" for sc in tm["scenes"])
