"""ผลลัพธ์ต้องเท่าเดิมกับ fixture ที่ตรวจด้วยหูแล้ว (Tomorrowland voiceover + เสียงจำลอง)
ถ้าตั้งใจแก้ตรรกะจนผลเปลี่ยน: ตรวจว่าดีขึ้นจริง แล้วรัน  python tests/update_golden.py"""

import json

import pytest

from conftest import fixture
from cutzeed_worker.pipeline import Params, analyze, load_transcript

CASES = [
    ("tomorrowland", "tomorrowland.script.txt"),
    ("tomorrowland_noscript", None),
    ("synthetic", "synthetic.script.txt"),
]


def run_case(name, script):
    asr = "tomorrowland.asr.json" if name.startswith("tomorrowland") else f"{name}.asr.json"
    chunks, duration = load_transcript(fixture(asr))
    text = open(fixture(script), encoding="utf-8").read() if script else ""
    return analyze(chunks, duration, text, Params())


def approx_tree(a, b, path="$"):
    if isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-3), path
    elif isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            approx_tree(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            approx_tree(x, y, f"{path}[{i}]")
    else:
        assert a == b, path


@pytest.mark.parametrize("name,script", CASES)
def test_golden(name, script):
    res = run_case(name, script)
    exp = json.load(open(fixture(f"{name}.expected.json"), encoding="utf-8"))
    got = {"intervals": [list(x) for x in res["intervals"]],
           "categories": [c["category"] for c in res["chunks"]],
           "actions": [c["action"] for c in res["chunks"]],
           "timing": res["timing"], "warnings": res["warnings"]}
    for key in ("categories", "actions", "intervals", "timing", "warnings"):
        approx_tree(got[key], exp[key], key)


def test_tomorrowland_scene_timing_sane():
    tm = run_case("tomorrowland", "tomorrowland.script.txt")["timing"]
    assert [s["label"] for s in tm["scenes"]] == [str(i) for i in range(1, 11)]
    assert [b["label"] for b in tm["beats"]] == ["8.1", "8.2", "8.3", "8.4"]
    times = [s["time"] for s in tm["scenes"]]
    assert times == sorted(times) and times[0] == 0.0
    assert sum(s["duration"] for s in tm["scenes"]) == pytest.approx(tm["total"], abs=1e-2)
