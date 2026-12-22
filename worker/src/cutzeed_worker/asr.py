"""ถอดเสียงทีละท่อนด้วย Whisper (mlx-whisper บน Mac M-series / faster-whisper ที่อื่น)

ถอดทีละท่อน (ไม่ถอดทั้งไฟล์) เพราะ Whisper ชอบ "เกลา" คำพูดซ้ำ/เทคเสียทิ้งเมื่อถอดยาวๆ
"""

from __future__ import annotations

import platform

import numpy as np

from .audio import SR
from .chunk import Chunk


class Transcriber:
    def __init__(self, backend: str = "auto", model: str | None = None, log=print):
        if backend == "auto":
            backend = "faster"
            if platform.system() == "Darwin" and platform.machine() == "arm64":
                try:
                    import mlx_whisper  # noqa: F401
                    backend = "mlx"
                except ImportError:
                    pass
        self.backend = backend
        if backend == "mlx":
            import mlx_whisper
            self._mlx = mlx_whisper
            self.model = model or "mlx-community/whisper-large-v3-turbo"
        else:
            from faster_whisper import WhisperModel
            self.model = model or "large-v3-turbo"
            self._fw = WhisperModel(self.model, device="auto", compute_type="auto")
        log(f"[whisper] backend={self.backend} model={self.model}")

    def __call__(self, audio: np.ndarray) -> tuple[str, list]:
        """คืน (text, [[start, end, word, probability], ...]) เวลาเทียบกับต้นท่อน
        probability = ความมั่นใจของ Whisper ต่อเศษคำนั้น (0–1) ใช้หาคำที่น่าจะฟังผิด"""
        words = []
        if self.backend == "mlx":
            res = self._mlx.transcribe(audio, path_or_hf_repo=self.model, language="th",
                                       word_timestamps=True,
                                       condition_on_previous_text=False, verbose=None)
            text = res.get("text", "")
            for seg in res.get("segments", []):
                for w in seg.get("words", []) or []:
                    words.append([float(w["start"]), float(w["end"]), w["word"],
                                  round(float(w.get("probability", 1.0)), 3)])
        else:
            segs, _ = self._fw.transcribe(audio, language="th", word_timestamps=True,
                                          condition_on_previous_text=False, beam_size=5)
            parts = []
            for seg in segs:
                parts.append(seg.text)
                for w in seg.words or []:
                    words.append([float(w.start), float(w.end), w.word,
                                  round(float(getattr(w, "probability", 1.0)), 3)])
            text = "".join(parts)
        return text.strip(), words


def transcribe_chunks(audio: np.ndarray, speech, transcriber, progress=None,
                      log=print) -> list[Chunk]:
    chunks = []
    pad = int(0.1 * SR)
    for i, (s, e) in enumerate(speech):
        a = audio[max(0, int(s * SR) - pad): min(len(audio), int(e * SR) + pad)]
        offset = max(0.0, s - 0.1)
        text, words = transcriber(a)
        words = [[round(w[0] + offset, 3), round(w[1] + offset, 3), *w[2:]] for w in words]
        log(f"  #{i:03d} {s:7.2f}-{e:7.2f}  {text}")
        chunks.append(Chunk.clean(i, round(s, 3), round(e, 3), text, words))
        if progress:
            progress(i + 1, len(speech), text)
    return chunks
