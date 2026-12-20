"""โหมดไม่มีสคริปต์: สร้าง prompt จาก transcript + ใช้ผลตัดสินของ LLM กับท่อน (pure — ไม่เรียก API)"""

from __future__ import annotations

from rapidfuzz import fuzz

from .chunk import Chunk
from .fillers import apply_mid_fillers
from .takes import FILLER_REASON, prepare_chunk

PROMPT_VERSION = 2          # เปลี่ยน prompt/schema แล้วเพิ่มเลขนี้ → cache เก่าใช้ไม่ได้

# ทิ้งท่อนว่าเป็นเทคเก่า (retake): ท่อนยาวต้องมีหลักฐานว่าถูกพูดซ้ำจริง
SHORT_FRAGMENT = 15         # ท่อนสั้นกว่านี้ (ตัวอักษรหลัง normalize) = เศษคำ เชื่อ AI ได้เลย
RETAKE_MIN_SIM = 50         # ท่อนยาว: ต้องคล้ายท่อนที่พูดแทน (fuzz.partial_ratio) อย่างน้อยเท่านี้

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
                },
                "required": ["idx", "action", "category", "reason", "replaced_by"],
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


def retake_rejection(c: Chunk, replaced_by, by_chunk: dict[int, Chunk]) -> str | None:
    """เช็กว่า AI ทิ้งท่อน c เป็นเทคเก่าได้จริงไหม → None = ทิ้งได้, ข้อความ = เหตุผลที่ไม่ยอมทิ้ง
    ท่อนสั้น (เศษคำ) เชื่อ AI; ท่อนยาวต้องคล้ายท่อนที่พูดแทน (กันตัดเนื้อหาจริงหาย)"""
    if len(c.norm_text) <= SHORT_FRAGMENT:
        return None
    r = by_chunk.get(replaced_by) if isinstance(replaced_by, int) else None
    if r is None or r.idx <= c.idx or not r.norm_text:
        return "AI บอกว่าเป็นเทคเก่า แต่ไม่ได้ระบุท่อนที่พูดแทน → เก็บไว้"
    sim = fuzz.partial_ratio(c.norm_text, r.norm_text)
    if sim < RETAKE_MIN_SIM:
        return (f"AI บอกว่าเป็นเทคเก่าของท่อน #{r.idx} แต่ข้อความไม่ค่อยซ้ำกัน "
                f"(คล้าย {sim:.0f}%) → เก็บไว้")
    return None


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
        if d and d.get("action") == "drop" and d.get("category") in _DROP_CATEGORIES:
            why_not = (retake_rejection(c, d.get("replaced_by"), by_chunk)
                       if d["category"] == "retake" else None)
            if why_not is None:
                c.action, c.category = "drop", d["category"]
                c.reason = str(d.get("reason") or "").strip() or "AI ตัดสินว่าทิ้ง"
                continue
            c.reason = why_not
        if d is None:
            c.reason = "AI ไม่ได้ตัดสินท่อนนี้ → เก็บไว้"
        c.span = (0, 0)
        apply_mid_fillers(c)                     # เอ่อ/อ่า กลางท่อน
        kept.append(c)
    return kept
