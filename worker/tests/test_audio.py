from cutzeed_worker.audio import parse_silences, speech_from_silences
from cutzeed_worker.render import build_filter


def test_silence_parsing_and_speech():
    err = ("[silencedetect] silence_start: 0\n[silencedetect] silence_end: 1.5 | silence_duration: 1.5\n"
           "[silencedetect] silence_start: 3.2\n[silencedetect] silence_end: 4 | x\n"
           "[silencedetect] silence_start: 9.9\n")
    sil = parse_silences(err, 10.0)
    assert sil == [(0.0, 1.5), (3.2, 4.0), (9.9, 10.0)]
    assert speech_from_silences(sil, 10.0) == [(1.5, 3.2), (4.0, 9.9)]


def test_filter_graph_audio_and_video():
    g, maps = build_filter([(0.0, 1.0), (2.0, 3.5)], video=False)
    assert "concat=n=2:v=0:a=1[outa]" in g and "pcm_s16le" in maps
    g, maps = build_filter([(0.0, 1.0)], video=True)
    assert "[0:v]trim=start=0.0:end=1.0" in g and "libx264" in maps
