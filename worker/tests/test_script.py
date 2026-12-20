from conftest import fixture
from cutzeed_worker.script import Script, norm


def test_norm_numbers_and_readings():
    assert norm("ปี 2011 มี 114 ตู้") == "ปีสองพันสิบเอ็ดมีร้อยสิบสี่ตู้"
    assert norm("Tomorrowland ที่พัทยา", {"tomorrowland": "ทะมอโรแลนด์"}) == "ทะมอโรแลนด์ที่พัทยา"
    assert norm("เว้น วรรค, เครื่องหมาย!") == "เว้นวรรคเครื่องหมาย"


def test_norm_decimals():
    # ทศนิยมอ่านว่า "จุด" แล้วอ่านทีละหลัก
    assert norm("หนัก 1.5 กิโล") == "หนักหนึ่งจุดห้ากิโล"
    assert norm("0.25") == "ศูนย์จุดสองห้า"
    assert norm("1,299.50 บาท") == "พันสองร้อยเก้าสิบเก้าจุดห้าศูนย์บาท"
    # จุดท้ายประโยค / จุดไข่ปลา ไม่ใช่ทศนิยม
    assert norm("ราคา 199.") == "ราคาร้อยเก้าสิบเก้า"
    assert norm("มี 3...") == "มีสาม"


def test_parse_tomorrowland():
    sc = Script.parse(open(fixture("tomorrowland.script.txt"), encoding="utf-8").read())
    assert sc.readings["consciencia"] == "คอนเซียนเซีย"
    assert not any("บทพากย์" in s for s in sc.sentences)      # ชื่อเรื่องก่อนเลขแรกถูกข้าม
    assert not any("ทะ-มอ" in s for s in sc.sentences)        # ตารางคำอ่านไม่ใช่บท
    scenes = [m for m in sc.marks if m["kind"] == "scene"]
    beats = [m for m in sc.marks if m["kind"] == "beat"]
    assert [m["label"] for m in scenes] == [str(i) for i in range(1, 11)]
    assert [m["label"] for m in beats] == ["8.1", "8.2", "8.3", "8.4"]
    # "/" แรกของหน้า 8 อยู่หน้าคำว่า Rushmore
    assert sc.norm_text[beats[0]["pos"]:].startswith("รัชมอร์")
    assert sc.starts == sorted(sc.starts)


def test_empty_script():
    sc = Script.parse("")
    assert not sc and sc.sentences == [] and sc.marks == []


def test_short_phrases_merge_and_beats():
    sc = Script.parse("1\nสวัสดีครับทุกคน / วันนี้ / มาดูกัน\n2\nจบแล้วครับขอบคุณ")
    assert [m["label"] for m in sc.marks] == ["1", "1.1", "1.2", "2"]
    for s in sc.sentences[:-1]:
        assert len(norm(s)) >= 10 or s is sc.sentences[-1]
