"""โหมดไม่มีสคริปต์: สร้าง prompt จาก transcript + ใช้ผลตัดสินของ LLM กับท่อน (pure — ไม่เรียก API)"""

from __future__ import annotations

from difflib import SequenceMatcher

from rapidfuzz import fuzz

from .chunk import Chunk
from .fillers import apply_mid_fillers
from .parts import next_restart, split_parts
from .restarts import word_boundary
from .takes import FILLER_REASON, prepare_chunk

PROMPT_VERSION = 4          # เปลี่ยน prompt/schema แล้วเพิ่มเลขนี้ → cache เก่าใช้ไม่ได้

# ทิ้งท่อนว่าเป็นเทคเก่า (retake): ท่อนยาวต้องมีหลักฐานว่าถูกพูดซ้ำจริง
SHORT_FRAGMENT = 15         # ท่อนสั้นกว่านี้ (ตัวอักษรหลัง normalize) = เศษคำ เชื่อ AI ได้เลย
RETAKE_MIN_COVER = 60       # ท่อนยาว: ข้อความต้องถูกพูดซ้ำในท่อนที่พูดแทน ≥ เท่านี้ % ถึงจะทิ้งทั้งท่อน
RESTART_HEAD = 12           # หาจุดเริ่มพูดใหม่กลางท่อน: เทียบต้นท่อนที่พูดแทนกี่ตัวอักษร
RESTART_MIN_SIM = 80        #   ต้องคล้ายกันอย่างน้อยเท่านี้
PART_LOOKAHEAD = 2          # ช่วงย่อยที่เป็นเทคเก่า: หาว่าถูกพูดซ้ำในส่วนที่เหลือของท่อน + ท่อนถัดไปอีกกี่ท่อน
PART_SHORT_OFF = 20         # ช่วงย่อยที่พูดกับตัวเอง/filler ยาวไม่เกินนี้ (ตัวอักษร) เชื่อ AI ได้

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

ช่วงย่อย: ท่อนที่มีหลายประโยค ระบบแบ่งเป็นช่วงย่อยให้แล้ว (รหัสเช่น 15a, 15b) ตามจุดที่หยุดพูดหรือพูดซ้ำ
ถ้าท่อนนั้นเก็บไว้ แต่มีบางช่วงย่อยที่ควรตัด ให้ใส่ใน cut_parts (ช่วงย่อยที่ไม่ได้ใส่ = เก็บ):
- retake: ช่วงย่อยที่พูดผิดหรือพูดไม่จบ แล้วพูดใหม่ในช่วงย่อยถัดไปหรือท่อนถัดไป
  เช่น 7b "สั่งได้ที่ไล" แล้ว 7c "สั่งได้ที่ไลน์นะคะ" → ตัด 7b, replaced_by = "7c"
  หรือ 9b "เลี้ยวซ้ายตรงไป" แล้วท่อน #10 พูด "เลี้ยวขวาตรงไปนะคะ" → ตัด 9b, replaced_by = "10"
- off_script: พูดกับตัวเองหรือคนหลังกล้องปนอยู่ในท่อน เช่น "เอ๊ะ...ยังไงนะ", "ไม่ใช่ๆ"
- filler: มีแต่เสียง เอ่อ/อ่า
- ช่วงท้ายของท่อนที่ผู้พูดพูดใหม่หลังจากพูดว่า "ไม่ๆ"/"ผิด" (ท่อนพูดกับตัวเองคั่นอยู่) ก็เป็น retake
  เช่น 4c "แล้วเลี้ยวซ้าย" → #5 "ไม่ๆ" → #6 "แล้วเลี้ยวขวานะคะ" → ตัด 4c และทิ้ง #5
  ถ้าส่วนที่พูดผิดกินหลายช่วงย่อยติดกัน ให้ใส่ทุกช่วง
ไม่ต้องใส่ช่วงย่อยของท่อนที่ทิ้งทั้งท่อนแล้ว ห้ามตัดช่วงย่อยที่เป็นเนื้อหาซึ่งไม่ได้ถูกพูดซ้ำที่ไหนเลย
sure ของช่วงย่อยใช้หลักเดียวกับท่อน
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
        },
        "cut_parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "category": {"type": "string", "enum": ["retake", "off_script", "filler"]},
                    "reason": {"type": "string"},
                    "replaced_by": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "sure": {"type": "boolean"},
                },
                "required": ["part", "category", "reason", "replaced_by", "sure"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["decisions", "cut_parts"],
    "additionalProperties": False,
}

_DROP_CATEGORIES = {"retake", "off_script", "filler"}


def candidates(chunks: list[Chunk], db=None) -> list[Chunk]:
    """เตรียมท่อน (ตัด filler หัว/ท้าย + แบ่งช่วงย่อย) → ท่อนที่มีเนื้อหา ส่งให้ LLM ตัดสิน
    ท่อนที่ว่าง/มีแต่ filler ไม่ต้องส่ง (ทิ้งเองได้)
    db: ระดับเสียงทั้งคลิป (parts.energy_db) ใช้หาจุดหยุดพูดกลางท่อน — None = แบ่งจากข้อความอย่างเดียว"""
    for c in chunks:
        c.reset()
        prepare_chunk(c)
    cands = [c for c in chunks if c.norm_text]
    for i, c in enumerate(cands):
        nxt = [x.norm_text for x in cands[i + 1:i + 1 + PART_LOOKAHEAD]]
        c.parts = split_parts(c.idx, c.norm_words, c.raw_words, c.speech_start, c.speech_end,
                              db, nxt)
    return cands


def build_user_prompt(chunks: list[Chunk]) -> str:
    """รายการท่อนสำหรับ LLM:  #idx [start-end] ข้อความ  (+ ช่วงย่อยของท่อนที่แบ่งได้)"""
    lines = []
    for c in chunks:
        lines.append(f"#{c.idx} [{c.start:.2f}-{c.end:.2f}] {c.text.strip()}")
        lines += [f"    {p.id}: {p.text}" for p in c.parts]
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


def part_verdict(c: Chunk, k: int, d: dict, after: list[Chunk]) -> tuple[bool, str]:
    """AI บอกว่าช่วงย่อยที่ k ของท่อน c ควรตัด → เช็กหลักฐานในข้อความ → (ชัวร์ไหม, หมายเหตุ)
    - เทคเก่า: ข้อความต้องถูกพูดซ้ำในช่วงย่อยที่เหลือของท่อน หรือท่อนถัดๆ ไป
    - พูดกับตัวเอง/filler: ต้องสั้น (ช่วงยาวมักเป็นเนื้อหา)"""
    p = c.parts[k]
    if d.get("category") == "retake":
        later = "".join(x.norm for x in c.parts[k + 1:])
        later += "".join(x.norm_text for x in after[:PART_LOOKAHEAD])
        cov = coverage(p.norm, later)
        if cov >= RETAKE_MIN_COVER:
            return True, ""
        return False, f"ข้อความถูกพูดซ้ำแค่ {cov:.0f}%"
    if len(p.norm) <= PART_SHORT_OFF:
        return True, ""
    return False, "ช่วงยาว อาจเป็นเนื้อหา"


def tail_retakes(cands: list[Chunk]) -> None:
    """ท่อนที่เก็บไว้ แต่ท่อนถัดไปพูดท้ายท่อนนี้ใหม่ (AI อาจมองข้าม) → ตัดช่วงท้ายที่เป็นเทคเก่า
    เช่น "...ถึงร้านแล้ว | แล้วเลี้ยวซ้าย" → "ไม่ๆ" → "แล้วเลี้ยวขวานะคะ"
    ชัวร์เมื่อมีท่อนพูดกับตัวเองที่ทิ้งไปคั่นอยู่ (ผู้พูดบอกเองว่าผิด) ไม่งั้นแค่เสนอ"""
    for i, c in enumerate(cands):
        if c.action != "keep" or len(c.parts) < 2:
            continue
        between = []
        for r in cands[i + 1:i + 1 + PART_LOOKAHEAD]:
            k = next_restart(c.norm_words, r.norm_text) if r.action == "keep" else None
            if k is None:
                between.append(r)
                continue
            t = c.norm_words[k][0]
            tail = [p for p in c.parts if p.start >= c.norm_words[k - 1][1] - 0.05 and p.start <= t + 0.5]
            if not tail:
                break
            tail = c.parts[c.parts.index(tail[0]):]
            if (any(p.state == "drop" or p.suggest for p in tail) or tail[0] is c.parts[0]
                    or tail[0].start >= c.keep_end() - 0.05):    # ตัดท้ายไปแล้ว (AI บอกว่าเทคเก่า)
                break
            told = any(b.action == "drop" and b.category == "off_script" for b in between)
            for p in tail:
                p.category = "retake"
                p.reason = f"พูดใหม่ในท่อน #{r.idx}"
                if told:
                    p.state = "drop"
                else:
                    p.sure, p.suggest = False, "drop"
            break


def apply_part_decisions(cands: list[Chunk], part_ds: list[dict]) -> None:
    """ผลตัดสินช่วงย่อย → ตั้ง state/sure ให้ Part (ยังไม่ตัดจริง — pipeline.apply_parts ตัดทีหลัง
    เพื่อให้ผู้ใช้สลับเก็บ/ตัดทีละช่วงได้)"""
    where = {}
    for i, c in enumerate(cands):
        for k, p in enumerate(c.parts):
            where[p.id] = (i, k)
    for d in part_ds:
        loc = where.get(str(d.get("part") or ""))
        if loc is None or d.get("category") not in _DROP_CATEGORIES:
            continue
        c = cands[loc[0]]
        if c.action != "keep":
            continue
        p = c.parts[loc[1]]
        ok, note = part_verdict(c, loc[1], d, cands[loc[0] + 1:])
        p.category = d["category"]
        p.reason = str(d.get("reason") or "").strip() or "AI แนะนำให้ตัดช่วงนี้"
        if ok and d.get("sure") is not False:
            p.state = "drop"
        else:
            p.sure, p.suggest = False, "drop"
            if note:
                p.reason = f"{p.reason} ({note})"


def apply_decisions(chunks: list[Chunk], decisions: list[dict], db=None) -> list[Chunk]:
    """ใช้ผลตัดสินของ LLM → ตั้ง action/category/reason ให้ทุกท่อน, คืนท่อนที่เก็บ (เรียงตาม idx)
    ท่อนว่าง/filler ทิ้งเสมอ; ท่อนที่ LLM ไม่ตอบหรือตอบไม่ถูกรูปแบบ → เก็บไว้ก่อน (ปลอดภัยกว่า)
    รายการที่มี "part" = ผลตัดสินช่วงย่อย (ต้องใช้ db เดียวกับตอนส่งให้ AI รหัสช่วงจึงตรงกัน)"""
    by_idx, part_ds = {}, []
    for d in decisions:
        if isinstance(d, dict) and "part" in d:
            part_ds.append(d)
        elif isinstance(d, dict) and isinstance(d.get("idx"), int):
            by_idx[d["idx"]] = d
    cands = candidates(chunks, db)           # reset + เตรียม norm_text/speech_start + ช่วงย่อย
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
            c.sure, c.suggest = False, "keep"             # AI เอนไปทางเก็บ แต่ไม่มั่นใจ → ถามผู้ใช้ (แนะนำ "เก็บ")
            c.reason = ai_reason
        if d is None:
            c.reason = "AI ไม่ได้ตัดสินท่อนนี้ → เก็บไว้"
        c.span = (0, 0)
        apply_mid_fillers(c)                     # เอ่อ/อ่า กลางท่อน
        kept.append(c)
    apply_part_decisions(cands, part_ds)
    tail_retakes(cands)
    return kept
