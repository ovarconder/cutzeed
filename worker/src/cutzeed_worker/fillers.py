"""ตัด เอ่อ/อ่า กลางท่อน (pure) — หัว/ท้ายท่อนตัดไปแล้วใน prepare_chunk

ไม่ตัดคำที่มีความหมายได้: "เออ" (= ใช่), "อ่ะ" (คำลงท้าย), "อา" (คำทั่วไป)
โหมดมีสคริปต์: ถ้าสคริปต์เขียนคำนั้นไว้ = ตั้งใจพูด → ไม่ตัด
"""

from __future__ import annotations

from .chunk import Chunk
from .restarts import word_boundary

MID_FILLERS = {"เอ่อ", "อ่า", "อ้า", "อืม", "อึม", "เอิ่ม", "เอ้อ"}
MIN_CUT = 0.08               # ช่วงตัดสั้นกว่านี้ไม่คุ้ม (เสี่ยงเสียงสะดุด)


def apply_mid_fillers(c: Chunk, script_norm: str = "") -> None:
    """ตัด filler ที่อยู่ระหว่างคำ → เพิ่ม c.inner_cuts (เลี่ยงช่วงที่ถูกตัดไปแล้ว)"""
    words = [w for w in c.norm_words if c.speech_start <= w[0] < c.keep_end()]
    if len(words) < 3:
        return
    taken = list(c.inner_cuts)

    def free(w):
        mid = (w[0] + w[1]) / 2
        return not any(s <= mid <= e for s, e in taken)

    def is_filler(w):
        return w[2] in MID_FILLERS and w[2] not in script_norm and free(w)

    new_cuts, i = [], 1
    while i < len(words) - 1:
        if not is_filler(words[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(words) - 1 and is_filler(words[j + 1]):   # filler ติดกัน → ตัดรวด
            j += 1
        cut = (word_boundary(words, i), word_boundary(words, j + 1))
        if cut[1] - cut[0] >= MIN_CUT:
            new_cuts.append(cut)
        i = j + 1
    if not new_cuts:
        return
    c.inner_cuts = sorted(c.inner_cuts + new_cuts)
    note = f"ตัด เอ่อ/อ่า กลางท่อน {len(new_cuts)} จุด"
    if c.category == "keep":
        c.category = "trimmed"
    c.reason = f"{c.reason}; {note}" if c.reason else note
