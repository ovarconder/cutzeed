"""cutzeed-cut — ตัดเทคพูดผิดจากคำสั่ง (ใช้ทดสอบ/ประมวลผลทีละไฟล์)"""

from __future__ import annotations

import argparse
import json
import os

import anthropic
from dotenv import find_dotenv, load_dotenv

from .asr import Transcriber
from .audio import SR, has_video, load_audio
from .llm import DEFAULT_MODEL, LLMError, decide_takes, fix_subtitles, friendly_error
from .llm_fix import split_fixes
from .parts import energy_db
from .pipeline import (Params, analyze, get_chunks, report_text, write_fcpxml,
                       write_timing_files)
from .render import render


def llm_decisions(chunks, cache_path: str, model: str | None, db=None):
    """เรียก AI ตัดสินเทค; ใช้ไม่ได้ → None (กลับไปตัดแค่ filler) พร้อมบอกเหตุผล"""
    try:
        return decide_takes(chunks, cache_path, model, db=db)
    except (LLMError, anthropic.AnthropicError) as e:
        print(f"⚠ {friendly_error(e)}")
    print("  → ตัดแค่ช่วงเงียบ/เอ่อ แทน")
    return None


def llm_fixes(chunks, context: str, cache_path: str, model: str | None) -> dict[int, str]:
    """ให้ AI แก้คำผิดในซับ; ใช้ไม่ได้ → {} (ใช้ข้อความจากการถอดเสียงตามเดิม)"""
    try:
        fixes, unsure = split_fixes(chunks, fix_subtitles(chunks, context, cache_path, model), context)
        print(f"[AI] แก้ซับ {len(fixes)} ท่อน")
        if unsure:
            by = {c.idx: c for c in chunks}
            print(f"[AI] ไม่ชัวร์ {len(unsure)} ท่อน → ใช้คำเดิมไว้ก่อน (เลือกใช้ได้ใน editor หรือใส่บริบทเพิ่ม):")
            for i, t in sorted(unsure.items()):
                print(f"   #{i:03d} {by[i].text.strip()}\n        → {t}")
        return fixes
    except (LLMError, anthropic.AnthropicError) as e:
        print(f"⚠ {friendly_error(e)}")
        print("  → ใช้ซับจากการถอดเสียงตามเดิม")
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cutzeed-cut",
                                 description="ตัดเทคพูดผิดออกจากเสียงพากย์/วิดีโอ โดยเทียบกับสคริปต์")
    ap.add_argument("input", help="ไฟล์เสียงหรือวิดีโอ")
    ap.add_argument("script", nargs="?", default=None,
                    help="ไฟล์สคริปต์ .txt (ไม่ใส่ = ตัดแค่ช่วงเงียบกับ เอ่อ/อ่า)")
    ap.add_argument("-o", "--out-dir", default=None)
    ap.add_argument("--backend", choices=["auto", "mlx", "faster"], default="auto")
    ap.add_argument("--model", default=None)
    d = Params()
    ap.add_argument("--noise-db", type=float, default=d.noise_db, help="ระดับที่ถือว่าเงียบ (dB)")
    ap.add_argument("--min-silence", type=float, default=d.min_silence, help="เงียบขั้นต่ำที่ใช้แบ่งท่อน (วิ)")
    ap.add_argument("--min-score", type=float, default=d.min_score, help="คะแนนขั้นต่ำที่ถือว่าตรงสคริปต์")
    ap.add_argument("--pad", type=float, default=d.pad, help="เผื่อหัว/ท้ายแต่ละท่อน (วิ)")
    ap.add_argument("--max-pause", type=float, default=d.max_pause, help="ช่วงเงียบธรรมชาติที่ยอมเก็บ (วิ)")
    ap.add_argument("--audio-only", action="store_true", help="ถึงเป็นวิดีโอก็ออกเป็นเสียงอย่างเดียว")
    ap.add_argument("--retranscribe", action="store_true", help="ไม่ใช้ cache ถอดเสียงใหม่")
    ap.add_argument("--dry-run", action="store_true", help="ทำรายงานอย่างเดียว ไม่ render")
    ap.add_argument("--no-llm", action="store_true",
                    help="ไม่มีสคริปต์ก็ไม่ใช้ AI (ตัดแค่ช่วงเงียบกับ เอ่อ/อ่า)")
    ap.add_argument("--context", default="",
                    help="บริบทให้ AI แก้คำผิดในซับ (ไม่มีสคริปต์) เช่น ชื่อร้าน เมนู สินค้า")
    ap.add_argument("--context-file", default=None, help="อ่านบริบทจากไฟล์ .txt")
    ap.add_argument("--llm-model", default=None,
                    help=f"รุ่น Claude ที่ใช้ตัดสินเทค (ค่าเริ่ม: env LLM_MODEL หรือ {DEFAULT_MODEL})")
    args = ap.parse_args(argv)
    load_dotenv(find_dotenv(usecwd=True))     # ANTHROPIC_API_KEY / LLM_MODEL จาก .env

    inp = os.path.abspath(args.input)
    base = os.path.splitext(os.path.basename(inp))[0]
    out_dir = os.path.abspath(args.out_dir or os.path.dirname(inp))
    os.makedirs(out_dir, exist_ok=True)
    p = lambda suffix: os.path.join(out_dir, base + suffix)
    params = Params(args.noise_db, args.min_silence, args.min_score, args.pad, args.max_pause)

    script_text = ""
    if args.script:
        with open(args.script, encoding="utf-8") as f:
            script_text = f.read()

    chunks, duration = get_chunks(inp, p("_transcript.json"), params,
                                  lambda: Transcriber(args.backend, args.model),
                                  retranscribe=args.retranscribe)
    decisions, db = None, None
    if script_text.strip():
        print("[3/3] เทียบกับสคริปต์ + เลือกเทค")
    elif args.no_llm:
        print("[3/3] ไม่มีสคริปต์ + ปิด AI → ตัดแค่ช่วงเงียบ/เอ่อ")
    else:
        print("[3/3] ไม่มีสคริปต์ → ให้ AI ตัดสินเทคซ้ำ")
        db = energy_db(load_audio(inp), SR)         # ระดับเสียง → แบ่งช่วงย่อยตามจุดที่หยุดพูด
        decisions = llm_decisions(chunks, p("_llm.json"), args.llm_model, db)
    fixes = {}
    if not script_text.strip() and not args.no_llm:
        context = args.context
        if args.context_file:
            with open(args.context_file, encoding="utf-8") as f:
                context = f"{context}\n{f.read()}".strip()
        fixes = llm_fixes(chunks, context, p("_llm_fix.json"), args.llm_model)
    res = analyze(chunks, duration, script_text, params, decisions=decisions,
                  subtitle_text=fixes, energy=db)
    report = report_text(os.path.basename(inp), res)
    print("\n" + report)
    with open(p("_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(p("_cuts.json"), "w", encoding="utf-8") as f:
        json.dump({"input": inp, **res}, f, ensure_ascii=False, indent=1)
    write_timing_files(p, res["timing"])
    if res["intervals"]:
        try:
            write_fcpxml(p("_cut.fcpxml"), inp, res["intervals"], res["timing"], base)
        except (RuntimeError, ValueError) as e:
            print(f"⚠ เขียน FCPXML ไม่ได้: {e}")

    if args.dry_run or not res["intervals"]:
        if not res["intervals"]:
            print("\nไม่มีท่อนที่เก็บไว้ — ลองลด --min-score หรือเช็คสคริปต์")
        return
    video = has_video(inp) and not args.audio_only
    out = p("_cut.mp4" if video else "_cut.wav")
    print(f"\nrender → {out}")
    render(inp, out, res["intervals"], video)
    print("เสร็จ")


if __name__ == "__main__":
    main()
