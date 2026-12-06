"""X-ASR transcription to the "[m:ss] Sn: text" contract (2026-11-05). sherpa-onnx CPU: silero VAD splits speech, pyannote +
campplus label speakers, X-ASR (zh-en, punctuation) decodes each VAD segment. Script conversion only (protected s2twp), never a
correction of what the ASR said. Run with /media/big-disk-2/xasr/venv.
Usage: xasr_transcribe.py AUDIO.wav OUT.txt [--threads 16] [--start 0 --dur 0] [--no-spk]"""
import argparse, os, sys, time

import numpy as np
import sherpa_onnx as so
import soundfile as sf

X = "/media/big-disk-2/xasr"; VM = os.path.expanduser("~/.local/share/VoxSum/models")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2twp_protected import protected_s2twp  # noqa: E402


def format_ts(t):
    t = int(t); h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def vad_segments(x, threads):
    c = so.VadModelConfig(); c.silero_vad.model = f"{X}/silero_vad.onnx"; c.silero_vad.threshold = 0.5
    c.silero_vad.min_silence_duration = 0.4; c.silero_vad.min_speech_duration = 0.25; c.silero_vad.max_speech_duration = 20.0
    c.sample_rate = 16000; c.num_threads = min(threads, 4)
    v = so.VoiceActivityDetector(c, buffer_size_in_seconds=1800); out = []
    for i in range(0, len(x), 512):
        v.accept_waveform(x[i:i + 512])
        while not v.empty():
            out.append((v.front.start, np.array(v.front.samples, dtype=np.float32))); v.pop()
    v.flush()
    while not v.empty():
        out.append((v.front.start, np.array(v.front.samples, dtype=np.float32))); v.pop()
    return out


def diarize(x, threads):
    c = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=f"{VM}/pyannote_segmentation_3_0.onnx"), num_threads=threads),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=f"{VM}/campplus_zh_en_fp16.onnx", num_threads=threads),
        clustering=so.FastClusteringConfig(threshold=0.6), min_duration_on=0.3, min_duration_off=0.5)
    assert c.validate(), "diarization config"
    return [(s.start, s.end, s.speaker) for s in so.OfflineSpeakerDiarization(c).process(x).sort_by_start_time()]


def speaker_of(a, b, turns):
    best, who = 0.0, None
    for s, e, k in turns:
        o = min(b, e) - max(a, s)
        if o > best:
            best, who = o, k
    return who


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("out"); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=0); ap.add_argument("--no-spk", action="store_true")
    a = ap.parse_args()
    x, sr = sf.read(a.wav, dtype="float32"); assert sr == 16000 and x.ndim == 1, "need 16 kHz mono"
    x = x[int(a.start * sr):int((a.start + a.dur) * sr) if a.dur else None]
    t0 = time.time(); segs = vad_segments(x, a.threads); t1 = time.time()
    turns = [] if a.no_spk else diarize(x, a.threads); t2 = time.time()
    rec = so.OfflineRecognizer.from_transducer(f"{X}/onnx/encoder-epoch-99-avg-1.onnx", f"{X}/onnx/decoder-epoch-99-avg-1.onnx",
                                               f"{X}/onnx/joiner-epoch-99-avg-1.onnx", f"{X}/onnx/tokens.txt", num_threads=a.threads, provider="cpu")
    conv = protected_s2twp(); lines = []; last = 0
    for st, sm in segs:
        s = rec.create_stream(); s.accept_waveform(sr, sm); rec.decode_stream(s); txt = conv(s.result.text.strip())
        if txt:
            b, e = st / sr, st / sr + len(sm) / sr
            who = speaker_of(b, e, turns); who = last if who is None else who; last = who
            lines.append(f"[{format_ts(a.start + b)}] S{who + 1}: {txt}")
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"{a.out}: {len(x) / sr / 60:.1f} min, {len(lines)} lines, {len({t[2] for t in turns})} speakers; vad {t1 - t0:.0f}s diar {t2 - t1:.0f}s asr {time.time() - t2:.0f}s", flush=True)
