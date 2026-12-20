"""โหมดไม่มีสคริปต์: สร้าง prompt จาก transcript + ใช้ผลตัดสินของ LLM กับท่อน (pure — ไม่เรียก API)"""

from __future__ import annotations

from .chunk import Chunk
from .takes import FILLER_REASON, prepare_chunk

PROMPT_VERSION = 1          # เปลี่ยน prompt/schema แล้วเพิ่มเลขนี้ → cache เก่าใช้ไม่ได้

SYSTEM_PROMPT = """\
คุณเป็นผู้ช่วยตัดต่อวิดีโอ/เสียงพากย์ภาษาไทย ผู้พูดอัดคลิปโดยไม่มีสคริปต์ พูดผิดแล้วพูดใหม่ได้หลายรอบ
คุณจะได้รายการ "ท่อน" ที่แบ่งตามช่วงเงียบ แต่ละท่อนมีเลข idx, เวลา (วินาที) และข้อความจากระบบถอดเสียงอัตโนมัติ
(ข้อความอาจสะกดผิดหรือฟังผิด ให้ดูความหมายโดยรวม)

งานของคุณ: ตัดสินทุกท่อนว่าเก็บ (keep) หรือทิ้ง (drop) เพื่อให้คลิปที่ตัดแล้วฟังลื่น ไม่มีเทคเสียซ้ำ

ทิ้งเมื่อ:
- retake: ท่อนนี้เป็นเทคเก่าของประโยคที่ผู้พูดพูดใหม่ในท่อนถัดๆ ไป (พูดผิด พูดไม่จบ หรือพูดซ้ำ)
  ให้เก็บเทคหลังสุดที่พูดครบ และทิ้งเทคก่อนหน้า รวมถึงท่อนที่พูดค้างครึ่งประโยคแล้วเริ่มใหม่
- off_script: ผู้พูดคุยกับตัวเองหรือคนหลังกล้อง ไม่ใช่เนื้อหา เช่น "เดี๋ยวพูดใหม่", "เอาใหม่", "ผิดๆ", "อัดอยู่ไหม"
  หรือข้อความที่ระบบถอดเสียงมโนขึ้นมาจากเสียงเงียบ/เสียงรบกวน (เช่น "ขอบคุณครับ" หรือ "ซับไทย..." โดดๆ ต้นหรือท้ายคลิป ที่ไม่เข้ากับเนื้อหา)
- filler: มีแต่เสียง เอ่อ/อ่า/อืม ไม่มีเนื้อหา

เก็บทุกท่อนที่เป็นเนื้อหาจริง ถ้าไม่แน่ใจให้เก็บ (ตัดเนื้อหาหายแย่กว่าเหลือท่อนซ้ำ)
ตอบทุก idx ที่ได้รับ ครั้งละหนึ่งรายการ เหตุผล (reason) เขียนภาษาไทยสั้นๆ เช่น "เทคเก่า → ใช้ท่อน #12 แทน"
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
                },
                "required": ["idx", "action", "category", "reason"],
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


def apply_decisions(chunks: list[Chunk], decisions: list[dict]) -> list[Chunk]:
    """ใช้ผลตัดสินของ LLM → ตั้ง action/category/reason ให้ทุกท่อน, คืนท่อนที่เก็บ (เรียงตาม idx)
    ท่อนว่าง/filler ทิ้งเสมอ; ท่อนที่ LLM ไม่ตอบหรือตอบไม่ถูกรูปแบบ → เก็บไว้ก่อน (ปลอดภัยกว่า)"""
    by_idx = {}
    for d in decisions:
        if isinstance(d, dict) and isinstance(d.get("idx"), int):
            by_idx[d["idx"]] = d
    candidates(chunks)                       # reset + เตรียม norm_text/speech_start
    kept = []
    for c in chunks:
        if not c.norm_text:
            c.action, c.category, c.reason = "drop", "filler", FILLER_REASON
            continue
        d = by_idx.get(c.idx)
        if d and d.get("action") == "drop" and d.get("category") in _DROP_CATEGORIES:
            c.action, c.category = "drop", d["category"]
            c.reason = str(d.get("reason") or "").strip() or "AI ตัดสินว่าทิ้ง"
            continue
        if d is None:
            c.reason = "AI ไม่ได้ตัดสินท่อนนี้ → เก็บไว้"
        c.span = (0, 0)
        kept.append(c)
    return kept
