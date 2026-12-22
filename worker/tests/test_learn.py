"""เรียนรู้จากที่ร้านแก้ซับ (ข้อความสังเคราะห์ ไม่ใช่คลิปจริง)"""

from cutzeed_worker.learn import extract_pairs, memory_hint, shop_memory


def test_word_fix_becomes_pair():
    pairs = extract_pairs("วันนี้มีชาไข่มุขมาขายนะคะ", "วันนี้มีชาไข่มุกมาขายนะคะ")
    assert len(pairs) == 1
    wrong, right = pairs[0]
    assert "มุข" in wrong and "มุก" in right


def test_not_learned_deleting_filler_or_rewriting():
    assert extract_pairs("สวัสดีค่ะ เอ่อ วันนี้ขายเสื้อ", "สวัสดีค่ะ วันนี้ขายเสื้อ") == []   # ลบคำ
    assert extract_pairs("วันนี้ขายเสื้อ", "วันนี้ขายเสื้อลายดอกสีชมพู") == []             # เติมคำ
    assert extract_pairs("วันนี้ขายเสื้อ", "โปรโมชั่นพิเศษสุดคุ้มเฉพาะเดือนนี้") == []       # เขียนใหม่
    assert extract_pairs("วันนี้ขายเสื้อ", "วันนี้ขายเสื้อ") == []
    assert extract_pairs("วันนี้ขายเสื้อ", "") == []                                    # ไม่แสดงซับ


def test_memory_counts_clips_and_forgets():
    clips = [{"3": [["มุข", "มุก"]], "5": [["มุข", "มุก"]]},   # คลิปเดียวแก้ 2 ที่ = นับ 1 คลิป
             {"1": [["มุข", "มุก"]], "2": [["ลาเต้", "ลาเต้"]]},
             {"0": [["คาราเมล", "คาราเมล"], ["ขนมปัง", "ขนมปังปิ้ง"]]}]
    mem = shop_memory(clips, manual=[{"from": "ช็อคโกแลต", "to": "ช็อกโกแลต"}])
    assert mem[0] == {"from": "มุข", "to": "มุก", "n": 2}
    assert {"from": "ช็อคโกแลต", "to": "ช็อกโกแลต", "n": 1} in mem
    assert all(r["from"] != "มุข" for r in shop_memory(clips, forgotten=["มุข"]))
    assert memory_hint(mem).splitlines()[0] == "มุข → มุก"
    assert memory_hint([]) == ""
