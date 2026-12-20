"""เทคเสียที่พูดใหม่ทันทีโดยไม่หยุด (อยู่ในท่อนเดียวกัน) — ใช้เวลารายคำ (pure)

ตัวอย่าง: "วันนี้จะมารีวิว ครีม | วันนี้จะมารีวิว เซรั่ม..." → ตัด "วันนี้จะมารีวิว ครีม" ออก
หลักฐาน 2 ชั้น:
  1. ข้อความตั้งแต่คำที่ k ขึ้นต้นเหมือนข้อความตั้งแต่คำที่ j (ยาว ≥ MIN_RESTART_CHARS) = พูดใหม่
  2. ตัดคำ j..k-1 ออกแล้ว ต้องตรงกับสคริปต์มากขึ้น (กันสคริปต์ที่พูดซ้ำจริง เช่น "ตัวนี้... ตัวนี้...")
"""

from __future__ import annotations

from rapidfuzz import fuzz

from .chunk import Chunk

MIN_RESTART_CHARS = 6    # ส่วนที่พูดซ้ำต้องยาวอย่างน้อยเท่านี้ (ตัวอักษรหลัง normalize)
MAX_ABORT_SEC = 8.0      # เทคที่พูดไม่จบ ยาวไม่เกินนี้
MIN_GAIN = 3             # ตัดแล้วคะแนนเทียบสคริปต์ต้องดีขึ้นอย่างน้อยเท่านี้


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def word_boundary(words, k: int) -> float:
    """จุดตัดระหว่างคำ k-1 กับ k: กลางช่องว่างถ้ามี ไม่งั้นต้นคำ k"""
    a, b = words[k - 1][1], words[k][0]
    return round((a + b) / 2, 3) if b > a else round(b, 3)


def find_restarts(words, script_sub: str) -> list[int]:
    """words = [(start, end, คำ normalize)] → index ของคำที่เก็บไว้ (หลังตัดเทคที่พูดไม่จบ)"""
    alive = list(range(len(words)))

    def text(idxs):
        return "".join(words[i][2] for i in idxs)

    changed = True
    while changed:
        changed = False
        base = fuzz.ratio(text(alive), script_sub)
        for kk in range(1, len(alive)):
            rest = text(alive[kk:])
            for jj in range(kk - 1, -1, -1):
                j, k = alive[jj], alive[kk]
                if words[k][0] - words[j][0] > MAX_ABORT_SEC:
                    break
                if _common_prefix(text(alive[jj:kk]), rest) < MIN_RESTART_CHARS:
                    continue
                new = alive[:jj] + alive[kk:]
                if fuzz.ratio(text(new), script_sub) >= base + MIN_GAIN:
                    alive, changed = new, True
                    break
            if changed:
                break
    return alive


def apply_restarts(c: Chunk, script_norm: str) -> None:
    """หาเทคเสียกลางท่อนของ c (ต้องมี span แล้ว) → เลื่อน speech_start / เพิ่ม inner_cuts"""
    if c.span is None or len(c.norm_words) < 2:
        return
    words = [w for w in c.norm_words if w[0] < c.keep_end()]
    alive = find_restarts(words, script_norm[c.span[0]:c.span[1]])
    if len(alive) == len(words) or not alive:
        return
    cuts = []
    if alive[0] > 0:                                   # เทคที่พูดไม่จบอยู่ต้นท่อน → เลื่อนจุดเริ่ม
        new_start = word_boundary(words, alive[0])
        cuts.append((c.speech_start, new_start))
        c.speech_start = new_start
    for a, b in zip(alive, alive[1:]):
        if b > a + 1:
            cut = (word_boundary(words, a + 1), word_boundary(words, b))
            c.inner_cuts.append(cut)
            cuts.append(cut)
    note = "ตัดช่วงที่พูดผิดแล้วพูดใหม่ทันที " + ", ".join(f"{s:.2f}–{e:.2f}s" for s, e in cuts)
    if c.category == "keep":
        c.category = "trimmed"
    c.reason = f"{c.reason}; {note}" if c.reason else note
