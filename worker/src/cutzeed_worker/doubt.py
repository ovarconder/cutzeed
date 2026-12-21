"""คำไหนน่าจะถอดเสียงผิด — ใช้ได้กับทุกคลิป แม้เป็นคำที่ระบบไม่เคยเจอ (pure)

หลัก: ไม่ต้องรู้ว่าคำที่ถูกคืออะไร แค่รู้ว่าตรงไหนควรให้คนดู
สัญญาณ: ความมั่นใจของ Whisper ต่อคำ (probability 0–1, คำ = ค่าต่ำสุดของเศษที่ประกอบกัน)

วัดกับคลิปพากย์ Tomorrowland (มีสคริปต์เป็นเฉลย, 322 คำ, ผิด 58):
  < 0.3 → เน้น 31 คำ ผิดจริง 68%, จับได้ 36% ของคำผิด
  < 0.5 → เน้น 65 คำ ผิดจริง 54%, จับได้ 60%
  (เช็กกับพจนานุกรมไม่ช่วย: ตัวตัดคำไทยหั่นทุกอย่างให้เป็นคำในพจนานุกรมอยู่แล้ว)
"""

from __future__ import annotations

from .chunk import Chunk

DOUBT_HIGH = 0.3     # ต่ำกว่านี้ = น่าสงสัยมาก (ผิดจริงราว 2 ใน 3)
DOUBT_LOW = 0.5      # ต่ำกว่านี้ = อาจผิด (ผิดจริงราวครึ่งหนึ่ง)


def doubt_level(p: float | None) -> int:
    """0 = ปกติ / ไม่มีข้อมูล, 1 = อาจผิด, 2 = น่าสงสัยมาก"""
    if p is None:
        return 0
    return 2 if p < DOUBT_HIGH else 1 if p < DOUBT_LOW else 0


def chunk_words(c: Chunk, kept: list[bool] | None = None) -> list[dict]:
    """คำของท่อน (หลังเตรียมแล้ว) สำหรับหน้าเว็บ: ข้อความ, เวลา, ความมั่นใจ, ระดับน่าสงสัย, เก็บไหม"""
    out = []
    conf = c.word_conf or [None] * len(c.norm_words)
    for i, ((s, e, _), raw, p) in enumerate(zip(c.norm_words, c.raw_words, conf)):
        out.append({"w": raw, "s": round(s, 3), "e": round(e, 3), "p": p,
                    "doubt": doubt_level(p), "kept": True if kept is None else kept[i]})
    return out
