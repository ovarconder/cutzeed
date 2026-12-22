"""เรียนรู้จากที่ร้านแก้ซับ → ช่วยคลิปถัดไป (pure)

หลัก: ร้านเดิมพูดชื่อร้าน/เมนู/สินค้าเดิมซ้ำทุกคลิป ระบบถอดเสียงก็มักฟังผิดแบบเดิม
ร้านแก้ซับเมื่อไหร่ → เทียบข้อความเดิมกับที่แก้ → ได้คู่ "คำที่ฟังผิด → คำที่ถูก"
คลิปถัดไป → ส่งคู่คำให้ AI ใช้เป็นแนวทางตอนแก้ซับ (ไม่แทนคำเองตรงๆ เพราะคำเดียวกันอาจถูกในอีกบริบท)

ไม่จำ: ลบคำทิ้ง (ตัดคำติดปาก), เติมคำใหม่, แก้ทั้งประโยคจนไม่เหลือเค้าเดิม (เขียนใหม่ ไม่ใช่แก้คำผิด)
"""

from __future__ import annotations

from difflib import SequenceMatcher

from rapidfuzz import fuzz

try:
    from pythainlp.tokenize import word_tokenize as _tokenize
except ImportError:
    _tokenize = None

MIN_SENTENCE_SIM = 50   # ทั้งประโยคต้องคล้ายของเดิมอย่างน้อยเท่านี้ (ต่ำกว่า = เขียนใหม่ ไม่เรียน)
MAX_PAIR_LEN = 24       # คู่คำยาวเกินนี้ = แก้ทั้งวลี ไม่ใช่คำผิด
MAX_HINTS = 40          # ส่งให้ AI ไม่เกินเท่านี้คู่ (คู่ที่เจอบ่อยก่อน)


def _tokens(text: str) -> list[str]:
    text = " ".join(text.split())
    if _tokenize is None:
        return text.split()
    return [t for t in _tokenize(text, engine="newmm", keep_whitespace=False) if t.strip()]


def _compact(s: str) -> str:
    return "".join(s.split())


def extract_pairs(before: str, after: str) -> list[list[str]]:
    """ข้อความเดิม (ถอดเสียง) กับที่ร้านแก้ → [[คำผิด, คำถูก], ...] เฉพาะช่วงที่ "เปลี่ยนคำ" """
    a, b = _compact(before), _compact(after)
    if not a or not b or a == b or fuzz.ratio(a, b) < MIN_SENTENCE_SIM:
        return []
    ta, tb = _tokens(before), _tokens(after)
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op != "replace":
            continue
        wrong, right = "".join(ta[i1:i2]), "".join(tb[j1:j2])
        if len(wrong) < 2 or wrong == right or max(len(wrong), len(right)) > MAX_PAIR_LEN:
            continue
        if [wrong, right] not in out:
            out.append([wrong, right])
    return out


def shop_memory(per_project: list[dict], forgotten: list[str] | None = None,
                manual: list[dict] | None = None) -> list[dict]:
    """รวมคู่คำจากทุกคลิปของร้าน → [{from, to, n}] (n = เจอในกี่คลิป) เรียงจากเจอบ่อย
    per_project: [{"<idx>": [[คำผิด, คำถูก], ...]}, ...] หนึ่ง dict ต่อคลิป
    forgotten: คำผิดที่ร้านสั่งให้ลืม · manual: คำที่ร้านสั่ง "แก้ทั้งคลิป" เอง (นับเป็นเจอ 1 คลิป)"""
    seen: dict[tuple, int] = {}
    for learned in per_project:
        pairs = {tuple(p) for ps in (learned or {}).values() for p in ps
                 if isinstance(p, (list, tuple)) and len(p) == 2}
        for p in pairs:
            seen[p] = seen.get(p, 0) + 1
    for w in manual or []:
        if w.get("from") and w.get("to"):
            p = (w["from"], w["to"])
            seen[p] = seen.get(p, 0) + 1
    skip = set(forgotten or [])
    rows = [{"from": a, "to": b, "n": n} for (a, b), n in seen.items() if a not in skip]
    return sorted(rows, key=lambda r: (-r["n"], r["from"]))


def memory_hint(memory: list[dict]) -> str:
    """คู่คำ → ข้อความแนวทางสำหรับ AI แก้ซับ ("" = ยังไม่มีอะไรให้จำ)"""
    rows = memory[:MAX_HINTS]
    return "\n".join(f"{r['from']} → {r['to']}" for r in rows)
