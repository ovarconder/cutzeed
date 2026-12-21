"""ช่วงย่อยในท่อน: แบ่งตามจุดหยุดพูด/พูดซ้ำ, AI ตัดทีละช่วง, ผู้ใช้สลับเก็บ/ตัดได้ (ข้อความสมมติ)"""

import pytest

from cutzeed_worker.chunk import Chunk
from cutzeed_worker.llm_takes import apply_decisions, build_user_prompt, candidates
from cutzeed_worker.parts import find_pauses, restart_cuts, snap, split_parts
from cutzeed_worker.pipeline import Params, analyze

LOUD, QUIET = -20, -60


def energy(duration, pauses):
    """ระดับเสียงสมมติ: ดังตลอด ยกเว้นช่วง pauses"""
    db = [LOUD] * int(duration * 100)
    for s, e in pauses:
        for i in range(int(s * 100), int(e * 100)):
            db[i] = QUIET
    return db


def words_at(start, items):
    """[(คำ, ยาวกี่วิ)] → [[s, e, คำ]] ต่อกันไม่มีช่องว่าง (เหมือน Whisper ที่ช่วงหยุดถูกรวมเข้าไปในคำ)"""
    out, t = [], start
    for w, d in items:
        out.append([round(t, 3), round(t + d, 3), w])
        t += d
    return out


def test_find_pauses_ignores_short_gaps_and_blips():
    db = energy(5, [(1.0, 1.1), (2.0, 2.2), (2.22, 2.5), (3.0, 3.5)])
    # 0.1 วิ = เสียงพยัญชนะกลางคำ ไม่นับ · 2.0–2.5 มีเสียงแทรก 0.02 วิ = ช่วงหยุดเดียว
    assert find_pauses(db, 0, 5) == [(2.0, 2.5), (3.0, 3.5)]


def test_snap_moves_to_quietest_point():
    db = energy(2, [(1.08, 1.12)])
    t, quiet = snap(1.0, db)
    assert 1.08 <= t <= 1.12 and quiet


def test_restart_cuts_take_longest_repeat():
    w = [(0, 1, x) for x in ["วันนี้", "สั่ง", "ได้", "ที่", "ไล", "สั่ง", "ได้", "ที่", "ไลน์"]]
    assert restart_cuts(w) == {1, 5}      # "สั่งได้ที่ไล" ถูกล้อมไว้ (ไม่แบ่งกลาง "สั่ง|ได้")


def test_split_at_pause_and_particle():
    words = [(0.0, 0.5, "ร้าน"), (0.5, 1.0, "เปิด"), (1.0, 1.4, "แล้ว"), (1.4, 1.8, "นะคะ"),
             (2.4, 2.8, "สั่ง"), (2.8, 3.2, "ได้"), (3.2, 3.6, "เลย")]
    raw = [w[2] for w in words]
    db = energy(4, [(1.9, 2.3)])
    parts = split_parts(3, words, raw, 0.0, 3.6, db)
    assert [p.text for p in parts] == ["ร้านเปิดแล้วนะคะ", "สั่งได้เลย"]
    assert parts[0].id == "3a" and parts[1].id == "3b"
    assert parts[0].end == parts[1].start and 2.05 <= parts[1].start <= 2.15   # ตัดกลางช่วงเงียบ
    assert parts[0].quiet
    # ไม่รู้ระดับเสียง → ยังแบ่งหลังคำลงท้ายได้
    assert [p.text for p in split_parts(3, words, raw, 0.0, 3.6)] == ["ร้านเปิดแล้วนะคะ", "สั่งได้เลย"]


def test_no_split_before_particle_or_tiny_part():
    words = [(0.0, 0.5, "อร่อย"), (0.5, 1.0, "มาก"), (1.5, 2.0, "นะคะ")]
    assert split_parts(0, words, [w[2] for w in words], 0.0, 2.0, energy(2, [(1.05, 1.45)])) == []


def sample():
    """ท่อน 0: "ร้านเปิดแล้วนะคะ | สั่งได้ที่ไล | สั่งได้ที่ไลน์นะคะ"  ท่อน 1: เนื้อหาต่อ"""
    w0 = words_at(1.0, [("ร้าน", .3), ("เปิด", .3), ("แล้ว", .3), ("นะคะ", .8),
                        ("สั่ง", .3), ("ได้", .2), ("ที่", .2), ("ไล", .8),
                        ("สั่ง", .3), ("ได้", .2), ("ที่", .2), ("ไลน์", .3), ("นะคะ", .3)])
    w1 = words_at(6.0, [("ส่ง", .3), ("ฟรี", .3), ("ทุก", .3), ("วัน", .3), ("ค่ะ", .3)])
    db = energy(8, [(2.4, 2.65), (3.95, 4.25)])
    c0 = Chunk(0, 1.0, 5.2, "ร้านเปิดแล้วนะคะ สั่งได้ที่ไล สั่งได้ที่ไลน์นะคะ", w0)
    c1 = Chunk(1, 6.0, 7.5, "ส่งฟรีทุกวันค่ะ", w1)
    return [c0, c1], db


def keep(idx):
    return {"idx": idx, "action": "keep", "category": "keep", "reason": "", "replaced_by": None,
            "sure": True}


def cut(part, category="retake", sure=True, by="0c"):
    return {"part": part, "category": category, "reason": "พูดใหม่", "replaced_by": by, "sure": sure}


def test_parts_in_prompt():
    chunks, db = sample()
    cands = candidates(chunks, db)
    assert [p.text for p in cands[0].parts] == ["ร้านเปิดแล้วนะคะ", "สั่งได้ที่ไล", "สั่งได้ที่ไลน์นะคะ"]
    prompt = build_user_prompt(cands)
    assert "    0b: สั่งได้ที่ไล\n" in prompt and "1a" not in prompt


def test_ai_cuts_retake_part_and_user_can_restore():
    chunks, db = sample()
    res = analyze(chunks, 8.0, "", Params(), decisions=[keep(0), keep(1), cut("0b")], energy=db)
    c0 = res["chunks"][0]
    b = next(p for p in c0["parts"] if p["id"] == "0b")
    assert b["state"] == "drop" and b["ai"] == "drop" and b["sure"]
    assert c0["inner_cuts"] == [[b["start"], b["end"]]]
    assert c0["sub_text"] == "ร้านเปิดแล้วนะคะ สั่งได้ที่ไลน์นะคะ"
    cut_len = b["end"] - b["start"]

    chunks, db = sample()
    back = analyze(chunks, 8.0, "", Params(), {"0b": "keep"},
                   decisions=[keep(0), keep(1), cut("0b")], energy=db)
    assert back["chunks"][0]["inner_cuts"] == []
    assert back["kept_seconds"] - res["kept_seconds"] == pytest.approx(cut_len, abs=0.01)


def test_unproven_or_unsure_part_is_only_suggested():
    chunks, db = sample()
    # "ร้านเปิดแล้วนะคะ" ไม่ได้ถูกพูดซ้ำที่ไหน → ไม่ตัดเอง แค่เสนอ
    res = analyze(chunks, 8.0, "", Params(), decisions=[keep(0), keep(1), cut("0a", by="0c")],
                  energy=db)
    a = res["chunks"][0]["parts"][0]
    assert a["state"] == "keep" and a["suggest"] == "drop" and not a["sure"]
    chunks, db = sample()
    res = analyze(chunks, 8.0, "", Params(), decisions=[keep(0), keep(1), cut("0b", sure=False)],
                  energy=db)
    assert res["chunks"][0]["parts"][1]["suggest"] == "drop"
    assert res["chunks"][0]["inner_cuts"] == []


def test_user_cuts_first_and_last_parts():
    chunks, db = sample()
    res = analyze(chunks, 8.0, "", Params(), {"0a": "drop", "0c": "drop"},
                  decisions=[keep(0), keep(1)], energy=db)
    c0 = res["chunks"][0]
    a, b, _ = c0["parts"]
    assert c0["keep_start"] == round(b["start"] - Params().pad, 3)
    assert c0["cut_end"] == b["end"]
    assert c0["sub_text"] == "สั่งได้ที่ไล"


def test_cutting_every_part_drops_chunk():
    chunks, db = sample()
    res = analyze(chunks, 8.0, "", Params(), {"0a": "drop", "0b": "drop", "0c": "drop"},
                  decisions=[keep(0), keep(1)], energy=db)
    assert res["intervals"][0][0] >= 6.0 - Params().pad - 1e-6      # เหลือแต่ท่อน 1


def test_part_ids_stable_between_prompt_and_apply():
    chunks, db = sample()
    ids = [p.id for p in candidates(chunks, db)[0].parts]
    apply_decisions(chunks, [keep(0), keep(1)], db)
    assert [p.id for p in chunks[0].parts] == ids


def test_tail_redone_after_self_correction_is_cut():
    """"...ส่งฟรีค่ะ | แล้วเลี้ยวซ้าย" → "ไม่ๆ" (ทิ้ง) → "แล้วเลี้ยวขวานะคะ" → ตัดท้ายท่อนแรกเอง แม้ AI ไม่ได้บอก"""
    w0 = words_at(1.0, [("ส่ง", .3), ("ฟรี", .3), ("ทุก", .3), ("วัน", .3), ("ค่ะ", .6),
                        ("แล้ว", .3), ("เลี้ยว", .3), ("ซ้าย", .3)])
    c0 = Chunk(0, 1.0, 3.7, "ส่งฟรีทุกวันค่ะ แล้วเลี้ยวซ้าย", w0)
    c1 = Chunk(1, 4.2, 4.8, "ไม่ๆ", words_at(4.2, [("ไม่", .3), ("ๆ", .3)]))
    c2 = Chunk(2, 5.5, 7.0, "แล้วเลี้ยวขวานะคะ",
               words_at(5.5, [("แล้ว", .3), ("เลี้ยว", .3), ("ขวา", .3), ("นะคะ", .3)]))
    off = {"idx": 1, "action": "drop", "category": "off_script", "reason": "พูดกับตัวเอง",
           "replaced_by": None, "sure": True}
    db = energy(8, [(2.65, 2.95)])
    res = analyze([c0, c1, c2], 8.0, "", Params(), decisions=[keep(0), off, keep(2)], energy=db)
    first = res["chunks"][0]
    assert [p["state"] for p in first["parts"]] == ["keep", "drop"]
    assert first["sub_text"] == "ส่งฟรีทุกวันค่ะ"
    # ไม่มีท่อน "ไม่ๆ" คั่น → แค่เสนอ ไม่ตัดเอง
    c0b = Chunk(0, 1.0, 3.7, c0.text, w0)
    c2b = Chunk(2, 5.5, 7.0, c2.text, c2.words)
    res = analyze([c0b, c2b], 8.0, "", Params(), decisions=[keep(0), keep(2)], energy=db)
    assert [p["suggest"] for p in res["chunks"][0]["parts"]] == [None, "drop"]
