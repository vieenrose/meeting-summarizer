"""Run the reading agent over evaluation transcripts against a vLLM endpoint.

Example (teacher sweep):
  python eval/run_teacher.py --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.6-35B-A3B \
      --transcripts data/transcripts --window-tokens 2000 4000 8000 --out runs/teacher
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from summarizer.agent import AgentConfig, ChatClient, ReadingAgent  # noqa: E402
from summarizer.baseline import MapReduceBaseline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="HF id for token counting (default: --model)")
    ap.add_argument("--transcripts", default="data/transcripts")
    ap.add_argument("--window-tokens", type=int, nargs="+", default=[4000])
    ap.add_argument("--out", default="runs/teacher")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--mode", choices=["agent", "mapreduce"], default="agent")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)

    def count_tokens(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    files = sorted(glob.glob(os.path.join(args.transcripts, "*.txt")))
    chat = ChatClient(args.base_url, args.model)

    for window in args.window_tokens:
        out_dir = os.path.join(args.out, args.mode, f"w{window}")
        os.makedirs(out_dir, exist_ok=True)
        runner = ReadingAgent if args.mode == "agent" else MapReduceBaseline
        agent = runner(chat, count_tokens, AgentConfig(window_tokens=window))

        def one(path: str) -> str:
            stem = os.path.splitext(os.path.basename(path))[0]
            dest = os.path.join(out_dir, f"{stem}.json")
            if os.path.exists(dest):
                return f"skip {stem}"
            t0 = time.time()
            result = agent.run(open(path, encoding="utf-8").read())
            result["elapsed_s"] = time.time() - t0
            with open(dest, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=1)
            return (f"w{window} {stem}: {result['windows']} windows, {len(result['notes'])} notes, "
                    f"{len(result['windows_without_notes'])} empty windows, {result['lookbacks']} lookbacks, "
                    f"{len(result['summary'])} points, {result['elapsed_s']:.0f}s")

        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for line in pool.map(one, files):
                print(line, flush=True)


if __name__ == "__main__":
    main()
