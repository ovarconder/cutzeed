"""แบ่งท่อนเป็นช่วงย่อย (กลุ่มคำ) ให้ AI/ผู้ใช้ตัดหรือเก็บได้ทีละช่วง (pure)

ท่อน (chunk) แบ่งตามช่วงเงียบยาว ≥ 0.35 วิ แต่คนพูดผิดแล้วพูดใหม่มักหยุดแค่แป๊บเดียว
เช่น "...ถึงร้านแล้วนะครับ | สั่งได้ที่ไล | สั่งได้ที่ไลน์นะครับ" อยู่ในท่อนเดียว → ตัดทั้งท่อนไม่ได้

จุดแบ่งช่วงย่อย (ต้องลงที่รอยต่อคำเสมอ):
  1. ช่วงหยุดพูดสั้นๆ ในท่อน (ดูจากระดับเสียงจริง ทุก 10 ms) — จุดตัด = กลางช่วงเงียบ
  2. พูดซ้ำทันที: ข้อความตั้งแต่คำที่ k ขึ้นต้นเหมือนตั้งแต่คำที่ j
  3. ท่อนถัดไปพูดใหม่ตั้งแต่กลางท่อนนี้ (ต้นท่อนถัดไปตรงกับข้อความตั้งแต่คำที่ k)
  4. หลังคำลงท้าย (ครับ/ค่ะ/นะคะ) ที่ยังพูดต่อ = จบประโยค
จุดที่ไม่มีช่วงเงียบ → เลื่อนไปจุดที่เสียงเบาที่สุดใกล้ๆ
"""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz

HOP = 0.01              # ระดับเสียง 1 ค่า ต่อ 10 ms
QUIET_DB = -35          # เบากว่านี้ = ไม่ได้พูด
MIN_PAUSE = 0.25        # หยุดพูดสั้นสุดที่ใช้แบ่ง (วิ) — สั้นกว่านี้มักเป็นเสียงพยัญชนะ ก/ป/ต กลางคำ
BLIP = 0.03             # เสียงแทรกสั้นๆ กลางช่วงหยุด (ลมหายใจ/คลิก) ไม่นับว่าพูด
EDGE = 0.05             # ช่วงเงียบที่ติดหัว/ท้ายท่อน ไม่ใช่จุดแบ่ง
NEAR = 0.45             # ช่วงเงียบต้องอยู่ห่างรอยต่อคำไม่เกินนี้ (เวลารายคำของ Whisper คลาดได้)
SNAP = 0.15             # จุดแบ่งที่ไม่มีช่วงเงียบ: หาจุดเสียงเบาสุดภายในเท่านี้
MIN_PART_CHARS = 5      # ช่วงย่อยสั้นกว่านี้ (ตัวอักษร) รวมกับช่วงข้างๆ
MIN_RESTART_CHARS = 6   # พูดซ้ำทันที: ส่วนที่ซ้ำต้องยาวอย่างน้อยเท่านี้
MAX_ABORT_SEC = 8.0     #   เทคที่พูดไม่จบยาวไม่เกินนี้
NEXT_HEAD = 12          # ต้นท่อนถัดไปที่ใช้หาจุดเริ่มพูดใหม่ (ตัวอักษร)
NEXT_MIN_SIM = 80       #   ต้องคล้ายกันอย่างน้อยเท่านี้
ENDINGS = ("ครับ", "ครับผม", "ค่ะ", "คะ", "จ้า", "ค่า")
PARTICLES = {"ครับ", "ครับผม", "ค่ะ", "คะ", "จ้า", "ค่า", "นะ", "นะครับ", "นะคะ", "ผม", "จ้ะ"}  # ไม่แบ่งก่อนคำพวกนี้


@dataclass
class Part:
    id: str                 # "15a", "15b" — เลขท่อน + ลำดับช่วง
    start: float            # จุดตัดหัว/ท้ายของช่วง (วินาที, absolute)
    end: float
    text: str               # ข้อความ (คำจาก Whisper)
    norm: str               # ข้อความ normalize (ใช้เทียบ)
    quiet: bool = True      # ขอบทั้งสองข้างอยู่ตรงช่วงเงียบ (ตัดแล้วเสียงไม่สะดุด)
    state: str = "keep"     # keep / drop (ผลของ AI)
    category: str = "keep"  # keep / retake / off_script / filler
    reason: str = ""
    sure: bool = True
    suggest: str | None = None   # ไม่ชัวร์: "drop" = AI เอนไปทางตัด (ยังเก็บไว้จนกว่าผู้ใช้เลือก)

    def to_dict(self) -> dict:
        return {"id": self.id, "start": round(self.start, 3), "end": round(self.end, 3),
                "text": self.text, "quiet": self.quiet, "ai": self.state,
                "category": self.category, "reason": self.reason,
                "sure": self.sure, "suggest": self.suggest}


def energy_db(audio, sr: int, hop: float = HOP) -> list[int]:
    """เสียง (numpy float) → ระดับเสียง dB ทุก hop วินาที (ปัดเป็นจำนวนเต็ม เก็บลงไฟล์ได้เล็ก)"""
    import numpy as np
    n = int(sr * hop)
    k = len(audio) // n
    if k == 0:
        return []
    rms = np.sqrt((np.asarray(audio[:k * n], dtype=np.float64).reshape(k, n) ** 2).mean(axis=1))
    return [int(round(x)) for x in 20 * np.log10(rms + 1e-9)]


def find_pauses(db, t0: float, t1: float, hop: float = HOP, quiet: float = QUIET_DB,
                min_len: float = MIN_PAUSE, blip: float = BLIP) -> list[tuple[float, float]]:
    """ช่วงหยุดพูดภายใน [t0, t1] → [(s, e)]"""
    i0, i1 = max(0, int(round(t0 / hop))), min(len(db), int(round(t1 / hop)))
    q = [db[i] < quiet for i in range(i0, i1)]
    nb = int(round(blip / hop))
    i = 0
    while i < len(q):                      # เสียงแทรกสั้นๆ ระหว่างช่วงเงียบ → นับเป็นเงียบ
        if q[i]:
            i += 1
            continue
        j = i
        while j < len(q) and not q[j]:
            j += 1
        if 0 < i and j < len(q) and j - i <= nb:
            q[i:j] = [True] * (j - i)
        i = j
    out, i = [], 0
    while i < len(q):
        if not q[i]:
            i += 1
            continue
        j = i
        while j < len(q) and q[j]:
            j += 1
        if (j - i) * hop >= min_len - 1e-9:
            out.append((round((i0 + i) * hop, 3), round((i0 + j) * hop, 3)))
        i = j
    return out


def snap(t: float, db, hop: float = HOP, win: float = SNAP) -> tuple[float, bool]:
    """เลื่อนจุดตัดไปจุดที่เสียงเบาที่สุดใกล้ๆ → (เวลา, เงียบจริงไหม)"""
    if not db:
        return t, False
    lo, hi = max(0, int((t - win) / hop)), min(len(db), int((t + win) / hop) + 1)
    if lo >= hi:
        return t, False
    best = min(range(lo, hi), key=lambda i: (db[i], abs(i * hop - t)))
    return round(best * hop + hop / 2, 3), db[best] < QUIET_DB


def _boundary(words, k: int) -> float:
    """รอยต่อคำ k-1 กับ k: กลางช่องว่างถ้ามี ไม่งั้นต้นคำ k"""
    a, b = words[k - 1][1], words[k][0]
    return (a + b) / 2 if b > a else b


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def restart_cuts(words) -> set[int]:
    """พูดซ้ำทันทีในท่อน → รอยต่อคำ (index) ที่ล้อมเทคที่พูดไม่จบ"""
    texts = [w[2] for w in words]
    out = set()
    for k in range(1, len(words)):
        rest = "".join(texts[k:])
        for j in range(k - 1, -1, -1):
            if words[k][0] - words[j][0] > MAX_ABORT_SEC:
                break
            if j > 0 and texts[j - 1] == texts[k - 1]:
                continue                       # ซ้ำต่อไปข้างหน้าได้อีก → ใช้จุดที่ยาวสุดแทน
            if _common_prefix("".join(texts[j:k]), rest) >= MIN_RESTART_CHARS:
                out.update({j, k} - {0})
                break
    return out


def next_restart(words, next_norm: str) -> int | None:
    """ท่อนถัดไปพูดใหม่ตั้งแต่คำที่ k ของท่อนนี้ → k (ไม่นับคำแรก = ทั้งท่อนเป็นเทคเก่า)"""
    m = min(NEXT_HEAD, len(next_norm))
    if m < MIN_RESTART_CHARS:
        return None
    for k in range(1, len(words)):
        tail = "".join(w[2] for w in words[k:])
        if len(tail) < m:
            break
        if fuzz.ratio(tail[:m], next_norm[:m]) >= NEXT_MIN_SIM:
            return k
    return None


def _join(texts: list[str]) -> str:
    out = ""
    for t in texts:
        if out and out[-1].isascii() and out[-1].isalnum() and t[:1].isascii() and t[:1].isalnum():
            out += " "
        out += t
    return out


def split_parts(idx: int, words, raw: list[str], speech_start: float, speech_end: float,
                db=None, next_norms=(), hop: float = HOP) -> list[Part]:
    """คำของท่อน → ช่วงย่อย (คืน [] ถ้าแบ่งไม่ได้ = ทั้งท่อนเป็นช่วงเดียว)
    words: [(start, end, คำ normalize)], raw: คำเดิมจาก Whisper (ลำดับเดียวกัน)
    db: ระดับเสียงทั้งคลิป (None = ไม่รู้ระดับเสียง ใช้แค่ข้อความ)
    next_norms: ข้อความ (normalize) ของท่อนถัดๆ ไป — ใช้หาจุดที่ท่อนถัดไปเริ่มพูดใหม่"""
    n = len(words)
    if n < 2:
        return []
    cuts: dict[int, tuple[float, bool]] = {}      # รอยต่อคำ k → (เวลาที่ตัด, ตรงช่วงเงียบ)
    if db:
        for s, e in find_pauses(db, speech_start, speech_end, hop):
            if s - speech_start < EDGE or speech_end - e < EDGE:
                continue
            dist = [(max(0.0, s - _boundary(words, k), _boundary(words, k) - e), k)
                    for k in range(1, n)]
            d, k = min(dist)
            if d <= NEAR and k not in cuts:
                cuts[k] = (round((s + e) / 2, 3), True)
    text_cuts = restart_cuts(words)
    for nxt in next_norms:
        k = next_restart(words, nxt)
        if k is not None:
            text_cuts.add(k)
    text_cuts |= {k for k in range(1, n) if words[k - 1][2].endswith(ENDINGS)}
    for k in sorted(text_cuts - set(cuts)):
        t = _boundary(words, k)
        cuts[k] = snap(t, db, hop) if db else (round(t, 3), False)
    for k in [k for k in cuts if words[k][2] in PARTICLES]:
        del cuts[k]                            # "...นะ | ครับ" (ลากเสียง) ไม่ใช่จุดแบ่ง

    # ช่วงย่อยที่สั้นเกินไป → คำลงท้ายรวมกับช่วงก่อนหน้า, คำลังเล (เออ) รวมกับช่วงถัดไป
    ks = sorted(cuts)
    while ks:
        bounds = [0] + ks + [n]
        short = [i for i in range(len(bounds) - 1)
                 if sum(len(w[2]) for w in words[bounds[i]:bounds[i + 1]]) < MIN_PART_CHARS]
        if not short:
            break
        i = short[0]
        to_prev = i == len(bounds) - 2 or words[bounds[i + 1] - 1][2].endswith(ENDINGS)
        ks.pop(i - 1 if (to_prev and i > 0) else i)
    # จุดตัดต้องเรียงตามเวลา และอยู่ในท่อน
    times, last = [], speech_start
    for k in ks:
        t = cuts[k][0]
        if last < t < speech_end:
            times.append((k, t, cuts[k][1]))
            last = t
    if not times:
        return []
    bounds = [(0, speech_start, True)] + times + [(n, speech_end, True)]
    parts = []
    for i, ((a, ta, qa), (b, tb, qb)) in enumerate(zip(bounds, bounds[1:])):
        pid = f"{idx}{chr(97 + i)}" if i < 26 else f"{idx}_{i}"
        parts.append(Part(pid, round(ta, 3), round(tb, 3), _join(raw[a:b]),
                          "".join(w[2] for w in words[a:b]), qa and qb))
    return parts


def merge_cuts(cuts) -> list[tuple[float, float]]:
    out = []
    for s, e in sorted(cuts):
        if out and s <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def part_cut_plan(parts: list[Part], drop: set[str], lo: float, hi: float, inner):
    """ช่วงย่อยที่ตัด → (จุดเริ่มใหม่, จุดจบใหม่, ช่วงตัดกลางท่อน) หรือ None ถ้าตัดหมดทุกช่วง
    lo/hi/inner: ส่วนที่เก็บอยู่แล้วก่อนตัดช่วงย่อย (หลังตัดท้าย/ตัดเทคเสีย)"""
    kept = [p for p in parts if p.id not in drop and p.end > lo and p.start < hi]
    kept = [p for p in kept
            if not any(s <= max(p.start, lo) and min(p.end, hi) <= e for s, e in inner)]
    if not kept:
        return None
    new_lo, new_hi = max(lo, kept[0].start), min(hi, kept[-1].end)
    cuts = [(max(p.start, new_lo), min(p.end, new_hi)) for p in parts
            if p.id in drop and p.end > new_lo and p.start < new_hi]
    cuts += [(max(s, new_lo), min(e, new_hi)) for s, e in inner if e > new_lo and s < new_hi]
    return new_lo, new_hi, [c for c in merge_cuts(cuts) if c[1] > c[0]]
