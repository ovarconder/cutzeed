"""ท่อนเสียง (แบ่งตามช่วงเงียบ) + ผลวิเคราะห์ของท่อน"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    idx: int
    start: float            # เวลาเริ่ม/จบ จาก silencedetect (วินาที, absolute)
    end: float
    text: str = ""
    words: list = field(default_factory=list)   # [[start, end, word, prob], ...] absolute (transcript เก่าไม่มี prob)

    # ผลวิเคราะห์ (คำนวณใหม่ทุกครั้งที่ analyze)
    norm_text: str = ""
    char_times: list = field(default_factory=list)
    speech_start: float = 0.0
    speech_end: float = 0.0
    score: float = 0.0
    span: tuple | None = None    # (s, e) ตำแหน่งในสคริปต์ (Script.norm_text)
    action: str = "keep"         # keep / drop
    category: str = "keep"       # keep / trimmed / adlib / retake / off_script / filler
    reason: str = ""
    cut_end: float | None = None  # ถ้าถูกตัดท้าย (เทคเสียต่อท้ายในท่อนเดียวกัน)
    norm_words: list = field(default_factory=list)  # [(start, end, คำ normalize)] หลังตัด filler หัว/ท้าย
    inner_cuts: list = field(default_factory=list)  # [(s, e)] ช่วงที่ตัดกลางท่อน (พูดผิดแล้วพูดใหม่ทันที)
    sure: bool = True             # ระบบมั่นใจในการตัดสินท่อนนี้ไหม (ไม่ชัวร์ → ให้ผู้ใช้เลือก)
    suggest: str | None = None    # ไม่ชัวร์: ทางเลือกที่ระบบเอนไปทาง ("drop" = อาจต้องตัด) — action ยังเป็น keep ไว้ก่อน
    raw_words: list = field(default_factory=list)   # คำเดิมจาก Whisper คู่กับ norm_words
    word_conf: list = field(default_factory=list)   # ความมั่นใจของ Whisper ต่อคำ (0–1 / None) คู่กับ norm_words
    parts: list = field(default_factory=list)       # ช่วงย่อย (parts.Part) — [] = ทั้งท่อนเป็นช่วงเดียว

    def reset(self):
        self.action, self.category, self.reason = "keep", "keep", ""
        self.cut_end, self.span, self.score = None, None, 0.0
        self.inner_cuts = []
        self.sure, self.suggest = True, None
        self.parts = []

    def keep_end(self) -> float:
        return self.cut_end if self.cut_end is not None else self.speech_end

    def to_cache(self) -> dict:
        return {"idx": self.idx, "start": self.start, "end": self.end,
                "text": self.text, "words": self.words}

    @classmethod
    def from_cache(cls, d: dict) -> "Chunk":
        return cls.clean(d["idx"], d["start"], d["end"], d.get("text", ""), d.get("words", []))

    @classmethod
    def clean(cls, idx, start, end, text, words) -> "Chunk":
        """ข้อความหลอนของ Whisper (ซ้ำวน/ยาวเกินพูดทัน) → ถือเป็นท่อนไม่มีคำพูด"""
        from .doubt import looks_hallucinated
        if looks_hallucinated(text, end - start):
            text, words = "", []
        return cls(idx, start, end, text, words)
