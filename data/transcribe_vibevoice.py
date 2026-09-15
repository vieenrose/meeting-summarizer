"""Transcribe evaluation audio with VibeVoice-ASR-Streaming-1.5B, chunk by chunk.

Saves, per session:
  <id>.chunks.json  every chunk's raw text verbatim, in order (the ground truth for the parser)
  <id>.txt          the summarizer transcript built by summarizer.ingest

Uses the model's own streaming_generate so chunking, lookahead and prompt match what the
phone-side stream will produce, but restarts it every --block-chunks chunks. streaming_generate
keeps one KV cache across every chunk it emits, and over a 2-hour recording that context grows
until the model locks into emitting "[Silence]" and never recovers (measured: sessions went quiet
anywhere from 22% to 99% of the way through). Each block starts from a fresh cache; the blocks are
concatenated in order, so chunk k is still the k-th window and timestamps stay arithmetic.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from summarizer.ingest import STREAMING_1P5B, chunks_to_transcript  # noqa: E402

MODEL = "microsoft/VibeVoice-ASR-Streaming-1.5B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", default="data/audio")
    ap.add_argument("--out-dir", default="data/transcripts")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="transcribe at most N files (0 = all)")
    ap.add_argument("--files", nargs="*", default=None, help="transcribe only these audio files")
    ap.add_argument("--block-chunks", type=int, default=200,
                    help="restart the stream every N chunks (200 ~ 9.8 min) to bound the KV cache")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.audio_utils import load_audio_use_ffmpeg
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    processor = VibeVoiceASRProcessor.from_pretrained(MODEL)
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()

    files = args.files if args.files else sorted(glob.glob(os.path.join(args.audio_dir, "*.m4a")))
    files = [f for f in files if not f.endswith(".part.m4a")]
    if args.limit:
        files = files[:args.limit]
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        chunks_path = os.path.join(args.out_dir, f"{stem}.chunks.json")
        if os.path.exists(chunks_path):
            print(f"skip {stem}")
            continue
        audio, _ = load_audio_use_ffmpeg(path, resample=True, target_sr=STREAMING_1P5B.sample_rate)
        seconds = len(audio) / STREAMING_1P5B.sample_rate
        t0 = time.time()
        chunks = []
        block_samples = args.block_chunks * STREAMING_1P5B.chunk_samples
        # Each block carries the lookahead of its final chunk, so the block boundary sees the same
        # audio the continuous stream would have seen there.
        lookahead_samples = STREAMING_1P5B.lookahead_frames * STREAMING_1P5B.frame_samples
        with torch.inference_mode():
            for start in range(0, len(audio), block_samples):
                block = audio[start:start + block_samples + lookahead_samples]
                if len(block) < STREAMING_1P5B.chunk_samples:
                    break
                produced = 0
                for _, _, text in model.streaming_generate(
                        audio_tensor=torch.from_numpy(block),
                        tokenizer=processor.tokenizer,
                        chunk_duration=STREAMING_1P5B.chunk_seconds,
                        text_audio_delay=STREAMING_1P5B.lookahead_frames * STREAMING_1P5B.frame_samples
                        / STREAMING_1P5B.sample_rate,
                        sample_rate=STREAMING_1P5B.sample_rate,
                        temperature=0.0):
                    # The padded lookahead can yield one chunk past this block; it belongs to the next.
                    if produced >= args.block_chunks:
                        break
                    chunks.append(text)
                    produced += 1
        elapsed = time.time() - t0
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump({"audio": path, "audio_seconds": seconds, "elapsed_s": elapsed,
                       "chunk_seconds": STREAMING_1P5B.chunk_seconds,
                       "block_chunks": args.block_chunks, "chunks": chunks},
                      f, ensure_ascii=False, indent=0)
        transcript = chunks_to_transcript(chunks, duration=seconds)
        with open(os.path.join(args.out_dir, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.write(transcript + "\n")
        print(f"{stem}: {seconds / 60:.0f} min audio, {len(chunks)} chunks, "
              f"{transcript.count(chr(10)) + 1} lines, RTF {elapsed / seconds:.3f}", flush=True)


if __name__ == "__main__":
    main()
