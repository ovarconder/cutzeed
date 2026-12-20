# CutZeed

ตัดต่อวิดีโออัตโนมัติสำหรับคนไทย — อัดมาอย่างเดียว พูดผิดกี่รอบก็ได้ ระบบตัดเทคเสียให้ไม่แหว่ง พร้อมซับไทยและเวลาของแต่ละหน้า

- แผนทั้งหมด: [docs/ROADMAP.md](docs/ROADMAP.md)
- เฟสปัจจุบัน: [docs/PHASE1_CUT.md](docs/PHASE1_CUT.md)
- กฎการทำงาน (สำหรับ Claude Code): [CLAUDE.md](CLAUDE.md)

## เริ่มใช้ (Mac)
ต้องมี [Homebrew](https://brew.sh)

**หน้าแก้ไข (UI):** ดับเบิลคลิก `start-editor.command` → เปิด http://localhost:5555
(ครั้งแรกติดตั้ง ffmpeg, uv และโมเดล Whisper ~1.5GB ให้เอง)
โปรเจกต์ที่สร้างใน editor เก็บไว้ที่ `~/CutZeed/projects/`

**คำสั่ง:**
```
cd worker
uv run --extra mlx cutzeed-cut ../samples/voice.m4a ../samples/script.txt
```

## พัฒนา
```
cd worker
uv sync --group dev
uv run pytest
```
