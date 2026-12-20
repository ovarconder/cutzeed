"""เขียน fixture *.expected.json ใหม่จากโค้ดปัจจุบัน (ใช้เมื่อแก้ตรรกะแล้วตรวจว่าดีขึ้นจริง)"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from conftest import fixture  # noqa: E402
from test_golden import CASES, run_case  # noqa: E402

for name, script in CASES:
    r = run_case(name, script)
    out = {"intervals": [list(x) for x in r["intervals"]],
           "categories": [c["category"] for c in r["chunks"]],
           "actions": [c["action"] for c in r["chunks"]],
           "timing": r["timing"], "warnings": r["warnings"]}
    with open(fixture(f"{name}.expected.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("updated", name)
