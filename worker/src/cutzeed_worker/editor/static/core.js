// ตรรกะร่วมของหน้าแก้ไข (คอม + มือถือ) — ต้องตรงกับ build_intervals ใน timing.py
const CZ = {
  // ท่อนนี้ถูกเก็บไหม (ค่าที่ผู้ใช้แก้เองชนะผลของระบบ; "full" = เก็บทั้งท่อน ดึงส่วนที่ระบบตัดกลับ)
  // c.gone = ผู้ใช้ตัดทุกช่วงย่อยของท่อน (คำนวณที่ server) → ทั้งท่อนหายไป
  isKept: (c, ov) => !c.gone && ["keep", "full"].includes(ov[c.idx] || c.action),

  // ท่อนที่เก็บ → ช่วงเวลา [[s, e]] ในต้นฉบับ
  // inner_cuts แบ่งท่อนเป็นชิ้น (ไม่เผื่อ pad เข้าไปในช่วงที่ตัด); ท่อนติดกันเงียบ ≤ maxPause รวมเป็นช่วงเดียว
  intervals(chunks, ov, maxPause){
    const pieces = c => {
      const full = ov[c.idx] === "full", b = [c.keep_start];
      if (!full) (c.inner_cuts || []).forEach(([s, e]) => b.push(s, e));
      b.push(full ? c.full_end : c.keep_end);
      const out = []; for (let i = 0; i < b.length; i += 2) out.push([b[i], b[i + 1], c.idx]); return out;
    };
    const iv = chunks.filter(c => CZ.isKept(c, ov)).flatMap(pieces).filter(x => x[1] > x[0]).sort((a, b) => a[0] - b[0]);
    const out = [];
    for (const [s, e, idx] of iv){
      const last = out[out.length - 1];
      if (last && (s <= last[1] || (idx === last[2] + 1 && s - last[1] <= maxPause))) { last[1] = Math.max(last[1], e); last[2] = idx; }
      else out.push([s, e, idx]);
    }
    return out.map(([s, e]) => [+s.toFixed(3), +e.toFixed(3)]);
  },

  // เวลาในต้นฉบับ → เวลาในคลิปที่ตัดแล้ว
  editedTime(intervals, t){ let acc = 0; for (const [s, e] of intervals){ if (t >= e) acc += e - s; else { if (t > s) acc += t - s; break; } } return acc; },
  // เวลาในคลิปที่ตัดแล้ว → เวลาในต้นฉบับ (ใช้ตอนลากแถบเลื่อน/ย้อน 5 วิ ในโหมด "ตัดแล้ว")
  sourceTime(intervals, et){ let acc = 0; for (const [s, e] of intervals){ if (et <= acc + (e - s)) return s + Math.max(0, et - acc); acc += e - s; }
    return intervals.length ? intervals[intervals.length - 1][1] : et; },
  editedLen: intervals => intervals.reduce((a, [s, e]) => a + e - s, 0),
  fmt(t){ t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, "0")}`; },
  dur: s => s == null ? "" : s < 60 ? `${Math.round(s)} วิ` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")} นาที`,
  esc: s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c])),
};
