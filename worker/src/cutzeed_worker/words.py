"""รวมเศษจาก Whisper เป็นคำไทย (pure)

Whisper ส่งภาษาไทยมาเป็นเศษตัวอักษร เช่น "เลื่อน" → 'เล','ื่','อน' ไม่ใช่คำ
ถ้าตัดตามรอยต่อของเศษ จุดตัดอาจอยู่กลางคำ → ใช้ PyThaiNLP แบ่งคำใหม่ แล้วให้เวลาจากเศษที่ประกอบเป็นคำนั้น
"""

from __future__ import annotations

try:
    from pythainlp.tokenize import word_tokenize as _tokenize
except ImportError:          # ไม่มี pythainlp → ใช้เศษเดิม
    _tokenize = None


def group_words(tokens: list) -> list[list]:
    """[[start, end, เศษ, (prob)], ...] → [[start, end, คำ, prob], ...] (ไม่รวมช่องว่าง)
    เวลาของแต่ละตัวอักษรเฉลี่ยตามสัดส่วนภายในเศษ; คำเริ่ม = เวลาตัวแรก, คำจบ = เวลาตัวสุดท้าย
    prob ของคำ = ค่าต่ำสุดของเศษที่ประกอบเป็นคำ (เศษไหนไม่มั่นใจ คำนั้นก็น่าสงสัย); ไม่มีข้อมูล = None"""
    def prob(t):
        return t[3] if len(t) > 3 else None

    if not tokens or _tokenize is None:
        return [[*t[:3], prob(t)] for t in tokens]
    chars, spans, probs = [], [], []
    for t in tokens:
        ws, we, w = t[:3]
        n = max(1, len(w))
        for k, ch in enumerate(w):
            chars.append(ch)
            spans.append((ws + (we - ws) * k / n, ws + (we - ws) * (k + 1) / n))
            probs.append(prob(t))
    text = "".join(chars)
    pieces = _tokenize(text, engine="newmm", keep_whitespace=True)
    if "".join(pieces) != text:                    # แบ่งแล้วต่อกลับไม่ได้ → ใช้เศษเดิม
        return [[*t[:3], prob(t)] for t in tokens]
    out, pos = [], 0
    for p in pieces:
        a, b = pos, pos + len(p)
        pos = b
        if p.strip():
            ps = [x for x in probs[a:b] if x is not None]
            out.append([round(spans[a][0], 3), round(spans[b - 1][1], 3), p.strip(),
                        min(ps) if ps else None])
    return out
