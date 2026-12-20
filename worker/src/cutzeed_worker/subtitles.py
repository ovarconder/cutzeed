"""ตัดบรรทัดซับไทย (pure) — แบ่งที่รอยต่อคำเท่านั้น (PyThaiNLP), เว้นวรรคเดิมเป็นจุดแบ่งที่ดีที่สุด

ซับ 1 อัน (ข้อความยาว) → การ์ดละไม่เกิน MAX_LINES บรรทัด, บรรทัดละไม่เกิน max_chars (ความกว้างที่เห็น)
เลือกจุดแบ่งด้วย DP: บรรทัดน้อยที่สุดก่อน → แต่ละบรรทัดยาวใกล้กัน → แบ่งตรงเว้นวรรค
"""

from __future__ import annotations

import re
import unicodedata

try:
    from pythainlp.tokenize import word_tokenize as _tokenize
except ImportError:
    _tokenize = None

MAX_LINE_CHARS = 30      # คลิปแนวตั้ง 9:16 ฟอนต์ขนาดอ่านง่าย
MAX_LINES = 2
_LINE_COST = 10_000      # ทุกบรรทัดที่เพิ่ม (ให้บรรทัดน้อยสุดก่อน)
_NO_SPACE_PENALTY = 150  # แบ่งตรงที่ไม่มีเว้นวรรค (ยังอยู่ที่รอยต่อคำ แต่กลางวลี)


def display_width(s: str) -> int:
    """ความกว้างที่เห็น: สระบน/ล่าง วรรณยุกต์ (หมวด Mn) ไม่กินที่"""
    return sum(1 for ch in s if unicodedata.category(ch) != "Mn")


def _tokens(text: str) -> list[str]:
    """คำ + ช่องว่าง (ช่องว่างหลายตัวรวมเป็น " ")"""
    text = re.sub(r"\s+", " ", text.strip())
    if _tokenize is None:
        return re.split(r"( )", text)
    out = []
    for t in _tokenize(text, engine="newmm", keep_whitespace=True):
        if t.isspace():
            if out and out[-1] != " ":
                out.append(" ")
        elif t:
            out.append(t)
    return out


def _lines(tokens: list[str], max_chars: int) -> list[str]:
    n = len(tokens)
    best = [0.0] + [float("inf")] * n        # best[i] = ต้นทุนต่ำสุดที่วาง tokens[:i] แล้วตัดบรรทัดที่ i
    back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(i - 1, -1, -1):
            line = "".join(tokens[j:i]).strip()
            w = display_width(line)
            if w > max_chars and i - j > 1:      # ยาวเกิน (ยอมเฉพาะคำเดียวที่ยาวกว่าบรรทัด)
                break
            if not line:
                continue
            at_space = i == n or tokens[i - 1] == " " or tokens[i] == " "
            cost = (best[j] + _LINE_COST + (max_chars - min(w, max_chars)) ** 2
                    + (0 if at_space else _NO_SPACE_PENALTY))
            if cost < best[i]:
                best[i], back[i] = cost, j
    out, i = [], n
    while i > 0:
        j = back[i]
        line = "".join(tokens[j:i]).strip()
        if line:
            out.append(line)
        i = j
    return out[::-1]


def split_subtitle(text: str, max_chars: int = MAX_LINE_CHARS,
                   max_lines: int = MAX_LINES) -> list[list[str]]:
    """ข้อความ → การ์ด [[บรรทัด, ...], ...]"""
    tokens = _tokens(text)
    if not "".join(tokens).strip():
        return []
    lines = _lines(tokens, max_chars)
    return [lines[i:i + max_lines] for i in range(0, len(lines), max_lines)]


MERGE_MAX_GAP = 0.3      # วลีห่างกันเกินนี้ (หยุดพูด) → ไม่รวม
MERGE_MAX_DUR = 7.0      # การ์ดที่รวมแล้วยาวไม่เกินนี้


def merge_subtitles(subs: list[dict], max_chars: int = MAX_LINE_CHARS,
                    max_lines: int = MAX_LINES) -> list[dict]:
    """รวมวลีสั้นที่ติดกันเป็นการ์ดเดียว (ซับทีละวลีบางอันขึ้นไม่ถึงวินาที อ่านไม่ทัน)
    รวมเมื่อ: บรรทัดเดียวกันในสคริปต์ (key "line"), ห่างกัน ≤ MERGE_MAX_GAP,
    การ์ดยาว ≤ MERGE_MAX_DUR และข้อความรวมยังอยู่ในการ์ดเดียว"""
    out: list[dict] = []
    for s in subs:
        if out:
            p = out[-1]
            text = f"{p['text']} {s['text']}"
            if (p.get("line") == s.get("line")
                    and s["start"] - p["end"] <= MERGE_MAX_GAP
                    and s["end"] - p["start"] <= MERGE_MAX_DUR
                    and len(split_subtitle(text, max_chars, max_lines)) == 1):
                out[-1] = {**p, "end": s["end"], "text": text}
                continue
        out.append(dict(s))
    return out


MIN_CARD_SEC = 0.5       # การ์ดที่แบ่งตามเวลาจริงต้องยาวอย่างน้อยเท่านี้ (ไม่งั้นใช้สัดส่วนความยาวแทน)


def _card_prefixes(text: str, cards: list[list[str]]) -> list[str]:
    """ข้อความ (เว้นวรรคเดียว) ก่อนต้นการ์ดที่ 2, 3, ..."""
    t, pos, out = re.sub(r"\s+", " ", text.strip()), 0, []
    for card in cards[:-1]:
        for line in card:
            pos = t.index(line, pos) + len(line)
        out.append(t[:pos])
    return out


def wrap_subtitles(subs: list[dict], max_chars: int = MAX_LINE_CHARS,
                   max_lines: int = MAX_LINES, time_at=None) -> list[dict]:
    """[{start, end, text}] → ซับที่ตัดบรรทัดแล้ว (บรรทัดคั่นด้วย \\n)
    ข้อความยาวเกิน 1 การ์ด → แยกเป็นหลายอัน แบ่งเวลาที่ต้นการ์ดถัดไป:
      time_at(sub, ข้อความก่อนหน้า) → เวลาที่เริ่มพูดคำถัดไป (จากเวลารายคำจริง) หรือ None
      ไม่มี / ได้เวลาที่ไม่สมเหตุผล → แบ่งตามสัดส่วนความยาวข้อความ"""
    out = []
    for s in subs:
        cards = split_subtitle(s["text"], max_chars, max_lines)
        if not cards:
            continue
        widths = [max(1, sum(display_width(x) for x in c)) for c in cards]
        prefixes = _card_prefixes(s["text"], cards) if time_at and len(cards) > 1 else []
        t = s["start"]
        for k, (card, w) in enumerate(zip(cards, widths)):
            if k == len(cards) - 1:
                end = s["end"]
            else:
                # สัดส่วนความยาวของเวลาที่เหลือ (การ์ดก่อนหน้าอาจใช้เวลาจริงไปแล้ว)
                end = round(t + (s["end"] - t) * w / sum(widths[k:]), 3)
                real = time_at(s, prefixes[k]) if prefixes else None
                left = len(cards) - k - 1          # การ์ดที่เหลือหลังจากนี้
                if (real is not None and real - t >= MIN_CARD_SEC
                        and s["end"] - real >= MIN_CARD_SEC * left):
                    end = round(real, 3)
            out.append({"start": t, "end": end, "text": "\n".join(card)})
            t = end
    return out
