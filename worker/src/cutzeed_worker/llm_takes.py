"""โหมดไม่มีสคริปต์: สร้าง prompt จาก transcript + ใช้ผลตัดสินของ LLM กับท่อน (pure — ไม่เรียก API)"""

from __future__ import annotations

from difflib import SequenceMatcher

from rapidfuzz import fuzz

from .chunk import Chunk
from .fillers import apply_mid_fillers
from .restarts import word_boundary
from .takes import FILLER_REASON, prepare_chunk

PROMPT_VERSION = 3          # เปลี่ยน prompt/schema แล้วเพิ่มเลขนี้ → cache เก่าใช้ไม่ได้

# ทิ้งท่อนว่าเป็นเทคเก่า (retake): ท่อนยาวต้องมีหลักฐานว่าถูกพูดซ้ำจริง
SHORT_FRAGMENT = 15         # ท่อนสั้นกว่านี้ (ตัวอักษรหลัง normalize) = เศษคำ เชื่อ AI ได้เลย
RETAKE_MIN_COVER = 60       # ท่อนยาว: ข้อความต้องถูกพูดซ้ำในท่อนที่พูดแทน ≥ เท่านี้ % ถึงจะทิ้งทั้งท่อน
RESTART_HEAD = 12           # หาจุดเริ่มพูดใหม่กลางท่อน: เทียบต้นท่อนที่พูดแทนกี่ตัวอักษร
RESTART_MIN_SIM = 80        #   ต้องคล้ายกันอย่างน้อยเท่านี้

SYSTEM_PROMPT = """\
คุณเป็นผู้ช่วยตัดต่อวิดีโอ/เสียงพากย์ภาษาไทย ผู้พูดอัดคลิปโดยไม่มีสคริปต์ พูดผิดแล้วพูดใหม่ได้หลายรอบ
คุณจะได้รายการ "ท่อน" ที่แบ่งตามช่วงเงียบ แต่ละท่อนมีเลข idx, เวลา (วินาที) และข้อความจากระบบถอดเสียงอัตโนมัติ
(ข้อความอาจสะกดผิดหรือฟังผิด ให้ดูความหมายโดยรวม)

งานของคุณ: ตัดสินทุกท่อนว่าเก็บ (keep) หรือทิ้ง (drop) เพื่อให้คลิปที่ตัดแล้วฟังลื่น ไม่มีเทคเสียซ้ำ

ทิ้งเมื่อ:
- retake: ท่อนนี้เป็นเทคเก่า คือมีท่อนหลังจากนี้ที่ "พูดเนื้อหาเดียวกันซ้ำ" (คำซ้ำกันหรือความหมายเดียวกัน)
  เพราะผู้พูดพูดผิด พูดไม่จบ หรือพูดซ้ำ ให้เก็บเทคหลังสุดที่พูดครบ และทิ้งเทคก่อนหน้า
  ต้องระบุ replaced_by = idx ของท่อนที่พูดเนื้อหานั้นซ้ำ
  ห้ามทิ้งประโยคที่เนื้อหาไม่ถูกพูดซ้ำที่ไหนเลย แม้จะฟังดูไม่จบหรือไม่ลื่น
  (ท่อนถัดไปที่ขึ้นเรื่องใหม่ ไม่ได้แปลว่าท่อนก่อนหน้าเป็นเทคเก่า)
- off_script: ผู้พูดคุยกับตัวเองหรือคนหลังกล้อง ไม่ใช่เนื้อหา เช่น "เดี๋ยวพูดใหม่", "เอาใหม่", "ผิดๆ", "อัดอยู่ไหม"
  หรือข้อความที่ระบบถอดเสียงมโนขึ้นมาจากเสียงเงียบ/เสียงรบกวน (เช่น "ขอบคุณครับ" หรือ "ซับไทย..." โดดๆ ต้นหรือท้ายคลิป ที่ไม่เข้ากับเนื้อหา)
- filler: มีแต่เสียง เอ่อ/อ่า/อืม ไม่มีเนื้อหา

เก็บทุกท่อนที่เป็นเนื้อหาจริง ถ้าไม่แน่ใจให้เก็บ (ตัดเนื้อหาหายแย่กว่าเหลือท่อนซ้ำ)
sure: true เมื่อมั่นใจ, false เมื่อกำกวม เช่น ไม่แน่ใจว่าเป็นเทคเก่าหรือเนื้อหาใหม่, เนื้อหาที่พูดใหม่ต่างจากเดิม
(เช่น บอกโปรผิดแล้วบอกโปรใหม่), ไม่แน่ใจว่าพูดกับตัวเองหรือเป็นเนื้อหา, ท้ายท่อนมีคำลังเล/พูดกับตัวเองปนอยู่
ท่อนที่ sure = false ผู้ใช้จะเป็นคนเลือกเองว่าจะตัดหรือเก็บ
ตอบทุก idx ที่ได้รับ ครั้งละหนึ่งรายการ เหตุผล (reason) เขียนภาษาไทยสั้นๆ เช่น "เทคเก่า → ใช้ท่อน #12 แทน"
replaced_by ใส่เฉพาะ retake ที่เหลือใส่ null
"""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "idx": {"type": "integer"},
                    "action": {"type": "string", "enum": ["keep", "drop"]},
                    "category": {"type": "string",
                                 "enum": ["keep", "retake", "off_script", "filler"]},
                    "reason": {"type": "string"},
                    "replaced_by": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "sure": {"type": "boolean"},
                },
                "required": ["idx", "action", "category", "reason", "replaced_by", "sure"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["decisions"],
    "additionalProperties": False,
}

_DROP_CATEGORIES = {"retake", "off_script", "filler"}


def candidates(chunks: list[Chunk]) -> list[Chunk]:
    """เตรียมท่อน (ตัด filler หัว/ท้าย) → ท่อนที่มีเนื้อหา ส่งให้ LLM ตัดสิน
    ท่อนที่ว่าง/มีแต่ filler ไม่ต้องส่ง (ทิ้งเองได้)"""
    for c in chunks:
        c.reset()
        prepare_chunk(c)
    return [c for c in chunks if c.norm_text]


def build_user_prompt(chunks: list[Chunk]) -> str:
    """รายการท่อนสำหรับ LLM:  #idx [start-end] ข้อความ"""
    lines = [f"#{c.idx} [{c.start:.2f}-{c.end:.2f}] {c.text.strip()}" for c in chunks]
    return "ท่อนทั้งหมด (เรียงตามเวลา):\n" + "\n".join(lines)


def coverage(a: str, b: str) -> float:
    """ข้อความ a ถูกพูดซ้ำใน b กี่ % (ตัวอักษรของ a ที่จับคู่ได้ใน b ตามลำดับ)"""
    if not a:
        return 0.0
    m = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return 100.0 * sum(x.size for x in m) / len(a)


def restart_word(c: Chunk, r: Chunk) -> int | None:
    """คำแรกในท่อน c ที่ผู้พูดเริ่มพูดสิ่งที่ท่อน r พูดใหม่ (ต้น r ตรงกับข้อความตั้งแต่คำนั้น) → index คำ"""
    words = c.norm_words
    m = min(RESTART_HEAD, len(r.norm_text))
    if m < 6:
        return None
    for k in range(len(words)):
        tail = "".join(w[2] for w in words[k:])
        if len(tail) < m:
            break
        if fuzz.ratio(tail[:m], r.norm_text[:m]) >= RESTART_MIN_SIM:
            return k
    return None


def retake_verdict(c: Chunk, replaced_by, by_chunk: dict[int, Chunk]):
    """AI บอกว่าท่อน c เป็นเทคเก่า → เช็กหลักฐานในข้อความ
    คืน ("drop", None) | ("trim", เวลาที่ตัด, เหตุผล) | ("keep", เหตุผลที่ไม่ยอมทิ้ง)
    - ท่อนสั้น (เศษคำ) เชื่อ AI
    - ท่อนยาวถูกพูดซ้ำเกือบทั้งท่อน → ทิ้งทั้งท่อน
    - พูดใหม่แค่ช่วงท้าย (เช่น "...ถึงร้านแล้วครับ ช่วงนี้มีโปร" → ท่อนหลังพูด "ช่วงนี้มีโปร" ใหม่)
      → ตัดเฉพาะตั้งแต่จุดที่เริ่มพูดใหม่ เก็บเนื้อหาช่วงแรกไว้"""
    if len(c.norm_text) <= SHORT_FRAGMENT:
        return ("drop", None)
    r = by_chunk.get(replaced_by) if isinstance(replaced_by, int) else None
    if r is None or r.idx <= c.idx or not r.norm_text:
        return ("keep", "AI บอกว่าเป็นเทคเก่า แต่ไม่ได้ระบุท่อนที่พูดแทน → เก็บไว้")
    cov = coverage(c.norm_text, r.norm_text)
    if cov >= RETAKE_MIN_COVER:
        return ("drop", None)
    k = restart_word(c, r)
    if k == 0:
        return ("drop", None)              # ขึ้นต้นเหมือนกัน แล้วพูดต่อผิด → ทั้งท่อนคือเทคเก่า
    if k is not None:
        return ("trim", word_boundary(c.norm_words, k),
                f"ตัดท้ายตั้งแต่ \"{c.norm_words[k][2]}...\" — พูดใหม่ในท่อน #{r.idx}")
    return ("keep", f"AI บอกว่าเป็นเทคเก่าของท่อน #{r.idx} แต่ข้อความถูกพูดซ้ำแค่ {cov:.0f}% "
                    f"และหาจุดที่เริ่มพูดใหม่ไม่เจอ → เก็บไว้")


def apply_decisions(chunks: list[Chunk], decisions: list[dict]) -> list[Chunk]:
    """ใช้ผลตัดสินของ LLM → ตั้ง action/category/reason ให้ทุกท่อน, คืนท่อนที่เก็บ (เรียงตาม idx)
    ท่อนว่าง/filler ทิ้งเสมอ; ท่อนที่ LLM ไม่ตอบหรือตอบไม่ถูกรูปแบบ → เก็บไว้ก่อน (ปลอดภัยกว่า)"""
    by_idx = {}
    for d in decisions:
        if isinstance(d, dict) and isinstance(d.get("idx"), int):
            by_idx[d["idx"]] = d
    candidates(chunks)                       # reset + เตรียม norm_text/speech_start
    by_chunk = {c.idx: c for c in chunks}
    kept = []
    for c in chunks:
        if not c.norm_text:
            c.action, c.category, c.reason = "drop", "filler", FILLER_REASON
            continue
        d = by_idx.get(c.idx)
        ai_reason = str((d or {}).get("reason") or "").strip()
        ai_sure = (d or {}).get("sure") is not False      # คำตอบเก่า (prompt v1–2) ไม่มี sure → ถือว่าชัวร์
        if d and d.get("action") == "drop" and d.get("category") in _DROP_CATEGORIES:
            v = (retake_verdict(c, d.get("replaced_by"), by_chunk)
                 if d["category"] == "retake" else ("drop", None))
            if v[0] == "drop" and ai_sure:
                c.action, c.category = "drop", d["category"]
                c.reason = ai_reason or "AI ตัดสินว่าทิ้ง"
                continue
            if v[0] == "trim":
                # จุดตัดยืนยันด้วยข้อความ (ท่อนหลังพูดซ้ำตั้งแต่ตรงนั้น) → ชัวร์ (ดึงกลับได้ใน editor)
                c.cut_end, c.category, c.reason = v[1], "trimmed", v[2]
            else:
                # AI อยากตัด แต่ไม่มั่นใจ หรือหลักฐานในข้อความไม่พอ → เก็บไว้ก่อน ให้ผู้ใช้เลือก
                c.sure, c.suggest = False, "drop"
                c.reason = ai_reason if v[0] == "drop" else f"{v[1]} · AI: {ai_reason}" if ai_reason else v[1]
        elif d and not ai_sure:
            c.sure, c.suggest = False, "drop"             # AI เก็บไว้ แต่ไม่มั่นใจ (เช่น มีคำลังเลปน)
            c.reason = ai_reason
        if d is None:
            c.reason = "AI ไม่ได้ตัดสินท่อนนี้ → เก็บไว้"
        c.span = (0, 0)
        apply_mid_fillers(c)                     # เอ่อ/อ่า กลางท่อน
        kept.append(c)
    return kept
