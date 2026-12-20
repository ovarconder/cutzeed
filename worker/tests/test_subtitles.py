"""ตัดบรรทัดซับไทย: ไม่ขาดกลางคำ, ไม่เกินความกว้าง, แบ่งเวลาเมื่อแยกการ์ด"""

import pytest
from pythainlp.tokenize import word_tokenize

from cutzeed_worker.subtitles import display_width, split_subtitle, wrap_subtitles
from cutzeed_worker.timing import srt_text

LONG = ("เลื่อนฟีดอยู่ดีๆ ก็เจอโพสต์นี้ครับ บอกว่าเวที Tomorrowland ที่พัทยาเนี่ย ก๊อปปราสาทบายน "
        "แล้วคอมเมนต์ก็บอกว่า ช่วยให้เครดิตเจ้าของเดิมด้วย")


def words_of(text):
    return {w for w in word_tokenize(text, engine="newmm", keep_whitespace=False)}


def test_display_width_ignores_upper_lower_marks():
    assert display_width("กิ่ง") == 2          # ก ง (ิ ่ ไม่กินที่)
    assert display_width("น้ำ") == 2           # น ำ
    assert display_width("ABC ดี") == 5


def test_short_text_unchanged():
    assert split_subtitle("สวัสดีครับ", 30) == [["สวัสดีครับ"]]


def test_long_text_never_breaks_inside_a_word():
    cards = split_subtitle(LONG, 30)
    whole = words_of(LONG)
    for card in cards:
        assert 1 <= len(card) <= 2
        for line in card:
            assert display_width(line) <= 30
            # ทุกบรรทัดต้องประกอบจากคำเต็มเท่านั้น (ไม่มีเศษคำ)
            assert words_of(line) <= whole, line
    # ข้อความครบ ไม่หาย ไม่เพิ่ม (ไม่นับช่องว่าง)
    assert "".join("".join(c) for c in cards).replace(" ", "") == LONG.replace(" ", "")


def test_prefers_breaking_at_spaces():
    text = "ทาแล้วผิวนุ่มขึ้นจริง ภายในหนึ่งสัปดาห์เท่านั้น"
    assert split_subtitle(text, 25) == [["ทาแล้วผิวนุ่มขึ้นจริง", "ภายในหนึ่งสัปดาห์เท่านั้น"]]


def test_two_lines_are_balanced():
    text = "วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เราที่หลายคนรอคอยกันมานาน"
    [card] = split_subtitle(text, 30)
    assert len(card) == 2
    a, b = (display_width(x) for x in card)
    assert abs(a - b) <= 8


def test_wrap_subtitles_splits_time_by_length():
    subs = [{"start": 10.0, "end": 20.0, "text": LONG}]
    out = wrap_subtitles(subs, 30)
    assert len(out) >= 2
    assert out[0]["start"] == 10.0 and out[-1]["end"] == 20.0
    for a, b in zip(out, out[1:]):
        assert a["end"] == b["start"]                 # ต่อกันไม่มีช่องว่าง/ไม่ทับ
    assert all("\n" not in x["text"] or x["text"].count("\n") == 1 for x in out)


def test_srt_has_two_line_cards():
    out = wrap_subtitles([{"start": 0.0, "end": 3.0,
                           "text": "วันนี้จะมารีวิวเซรั่มตัวใหม่ของแบรนด์เราที่หลายคนรอคอยกันมานาน"}], 30)
    srt = srt_text(out)
    assert srt.count("\n") == 4 and srt.startswith("1\n00:00:00,000 --> 00:00:03,000\n")


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_text(text):
    assert wrap_subtitles([{"start": 0, "end": 1, "text": text}], 30) == []


def sub(s, e, text, line=0):
    return {"start": s, "end": e, "text": text, "line": line}


def test_merge_short_phrases_into_one_card():
    from cutzeed_worker.subtitles import merge_subtitles
    subs = [sub(0.0, 1.0, "เลื่อนฟีดอยู่ดีๆ"), sub(1.0, 2.6, "ก็เจอโพสต์นี้ครับ"),
            sub(2.6, 3.3, "บอกว่าเวที"), sub(3.3, 4.3, "Tomorrowland")]
    out = merge_subtitles(subs)
    assert out[0]["start"] == 0.0 and out[-1]["end"] == 4.3
    assert len(out) < len(subs)
    for x in out:                                   # ทุกการ์ดยังอยู่ใน 2 บรรทัด
        assert len(split_subtitle(x["text"])) == 1


def test_merge_respects_script_lines_gaps_and_duration():
    from cutzeed_worker.subtitles import merge_subtitles
    assert len(merge_subtitles([sub(0, 1, "ประโยคแรก", 0), sub(1, 2, "ประโยคใหม่", 1)])) == 2
    assert len(merge_subtitles([sub(0, 1, "ก่อนหยุด"), sub(1.5, 2, "หลังหยุด")])) == 2
    assert len(merge_subtitles([sub(0, 5, "ยาวมาก"), sub(5, 8, "ต่ออีก")])) == 2
    assert len(merge_subtitles([sub(0, 1, "สั้น"), sub(1.2, 2, "ต่อ")])) == 1
