"""render ช่วงที่เก็บไว้ด้วย ffmpeg (trim + concat, fade 10ms กันเสียงคลิก)"""

from __future__ import annotations

from .audio import run


def build_filter(intervals, video: bool) -> tuple[str, list[str]]:
    parts, labels = [], []
    for i, (s, e) in enumerate(intervals):
        fo = max(0.0, (e - s) - 0.01)
        parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:st=0:d=0.01,afade=t=out:st={fo:.3f}:d=0.01[a{i}]")
        if video:
            parts.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[v{i}]")
            labels.append(f"[v{i}][a{i}]")
        else:
            labels.append(f"[a{i}]")
    n = len(intervals)
    if video:
        parts.append("".join(labels) + f"concat=n={n}:v=1:a=1[outv][outa]")
        maps = ["-map", "[outv]", "-map", "[outa]", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"]
    else:
        parts.append("".join(labels) + f"concat=n={n}:v=0:a=1[outa]")
        maps = ["-map", "[outa]", "-c:a", "pcm_s16le"]
    return ";".join(parts), maps


def render(inp: str, out: str, intervals, video: bool):
    if not intervals:
        raise ValueError("ไม่มีช่วงที่เก็บไว้")
    graph, maps = build_filter(intervals, video)
    r = run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", inp,
             "-filter_complex", graph, *maps, out])
    if r.returncode != 0:
        raise RuntimeError(f"render ไม่สำเร็จ:\n{r.stderr[:2000]}")
