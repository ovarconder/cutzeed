"""อ่านสคริปต์ → วลีที่ต้องพูด, ข้อความ normalize, ตารางคำอ่าน, จุดเปลี่ยนหน้า/จุด "/" """

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

try:
    from pythainlp.util import num_to_thaiword as _num2th
except ImportError:          # ไม่มี pythainlp ก็ทำงานได้ แค่ตัวเลขจะ match ไม่ดี
    _num2th = None

_KEEP = re.compile(r"[^\u0E00-\u0E7Fa-z0-9]")
MIN_PHRASE = 10              # วลีสั้นกว่านี้ (ตัวอักษรหลัง normalize) รวมกับวลีถัดไป


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")      # จุดต้องมีเลขตามหลังถึงเป็นทศนิยม


def _num_to_words(m: re.Match) -> str:
    whole, _, frac = m.group(0).replace(",", "").partition(".")
    n = int(whole)
    w = _num2th(n)
    if n >= 100 and w.startswith("หนึ่ง"):   # 114 → "ร้อยสิบสี่" แบบที่พูดจริง
        w = w[len("หนึ่ง"):]
    if frac:                                 # 1.25 → "หนึ่งจุดสองห้า" (หลังจุดอ่านทีละหลัก)
        w += "จุด" + "".join(_num2th(int(d)) for d in frac)
    return w


def norm(text: str, readings: dict[str, str] | None = None) -> str:
    """แปลงเป็นรูปที่ใช้เทียบ: คำอังกฤษ→คำอ่านไทย, ตัวเลข→คำไทย, ตัดเว้นวรรค/เครื่องหมาย"""
    text = unicodedata.normalize("NFC", text).lower()
    if readings:
        text = re.sub(r"[a-z][a-z'\-]*", lambda m: readings.get(m.group(0), m.group(0)), text)
    if _num2th:
        text = _NUM.sub(_num_to_words, text)
    return _KEEP.sub("", text)


@dataclass
class Script:
    sentences: list[str] = field(default_factory=list)   # วลีที่ต้องพูด (ข้อความเดิม)
    starts: list[int] = field(default_factory=list)      # ตำแหน่งเริ่มของแต่ละวลีใน norm_text
    norm_text: str = ""                                   # สคริปต์ทั้งหมดแบบ normalize ต่อกัน
    readings: dict[str, str] = field(default_factory=dict)
    marks: list[dict] = field(default_factory=list)      # {kind: scene|beat, label, scene, pos}
    phrase_lines: list[int] = field(default_factory=list)  # วลีแต่ละอันมาจากบรรทัดไหนของสคริปต์

    def norm(self, text: str) -> str:
        return norm(text, self.readings)

    def __bool__(self) -> bool:
        return bool(self.norm_text)

    @classmethod
    def parse(cls, script_text: str | None) -> "Script":
        """
        กติกา:
          - บรรทัดขึ้นต้น # = คอมเมนต์
          - บรรทัดเลขล้วน = เริ่มหน้าใหม่ (ถ้ามี จะข้ามทุกอย่างก่อนเลขแรก เช่นชื่อเรื่อง)
          - บรรทัดในวงเล็บทั้งบรรทัด = โน้ต
          - "/" = จุดเปลี่ยนภาพภายในหน้า
          - ตั้งแต่บรรทัด "คำอ่าน" ลงไป = ตารางคำอ่าน  Word = คำ-อ่าน
        """
        sc = cls()
        if not script_text or not script_text.strip():
            return sc
        body, in_readings = [], False
        for l in (x.strip() for x in script_text.splitlines()):
            if re.fullmatch(r"(คำอ่าน|วิธีอ่าน|pronunciation)\s*:?", l, re.I):
                in_readings = True
                continue
            if in_readings:
                m = re.fullmatch(r"(.+?)\s*=\s*(.+)", l)
                if m:
                    sc.readings[m.group(1).strip().lower()] = re.sub(r"[\s\-]", "", m.group(2))
                continue
            body.append(l)
        numbered = [i for i, l in enumerate(body) if re.fullmatch(r"\d+[.)]?", l)]
        if numbered:
            body = body[numbered[0]:]

        phrases: list[str] = []
        raw_marks: list[dict] = []          # ตำแหน่งแบบ (phrase, offset) ก่อนแปลงเป็น pos
        pending_scene, scene_now, beat_n = None, None, 0
        n = sc.norm

        def flush(buf_marks, phrase_idx, shift=0):
            for off, kind, label in buf_marks:
                raw_marks.append({"kind": kind, "label": label, "phrase": phrase_idx,
                                  "offset": shift + off, "scene": scene_now})

        for li, l in enumerate(body):
            if not l or l.startswith("#"):
                continue
            m = re.fullmatch(r"(\d+)[.)]?", l)
            if m:
                pending_scene, beat_n = m.group(1), 0
                continue
            if re.fullmatch(r"\(.*\)", l):
                continue
            # ภาษาไทยเว้นวรรคระหว่างวลี → แบ่งเป็นวลี (คนมักพูดใหม่ตั้งแต่ต้นวลี)
            buf, buf_marks = "", []
            if pending_scene is not None:
                scene_now, pending_scene = pending_scene, None
                buf_marks.append([0, "scene", scene_now])
            for p in re.split(r"(/)|\s+|\.\.+", l):
                if p == "/":
                    beat_n += 1
                    label = f"{scene_now}.{beat_n}" if scene_now else str(beat_n)
                    buf_marks.append([len(n(buf)), "beat", label])
                    continue
                if not p:
                    continue
                buf = f"{buf} {p}".strip()
                if len(n(buf)) >= MIN_PHRASE:
                    flush(buf_marks, len(phrases))
                    phrases.append(buf)
                    sc.phrase_lines.append(li)
                    buf, buf_marks = "", []
            if n(buf) or buf_marks:
                if phrases and len(n(buf)) < MIN_PHRASE:      # เศษท้ายบรรทัด → ต่อท้ายวลีก่อน
                    flush(buf_marks, len(phrases) - 1, len(n(phrases[-1])))
                    if n(buf):
                        phrases[-1] = f"{phrases[-1]} {buf}"
                else:
                    flush(buf_marks, len(phrases))
                    phrases.append(buf)
                    sc.phrase_lines.append(li)

        for p in phrases:
            sc.starts.append(len(sc.norm_text))
            sc.norm_text += n(p)
        sc.sentences = phrases
        for m in raw_marks:
            sc.marks.append({"kind": m["kind"], "label": m["label"], "scene": m["scene"],
                             "pos": sc.starts[m["phrase"]] + m["offset"]})
        return sc
