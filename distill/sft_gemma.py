"""LoRA SFT of Gemma-4-E2B on the gold teacher rows, with TRL.

The base is the QAT checkpoint (gemma-4-E2B-it-qat-q4_0-unquantized): the model the phone runs is
a quantized one, and fine-tuning the quantization-aware weights keeps the adapter closest to what
gets deployed.

Rows become prompt/completion pairs, so loss falls only on what the teacher wrote -- a window's
notes, or the final summary -- and never on the transcript the student is given to read. Sessions
listed in data/split.json are held out whole, because a window from a session seen in training
would make the evaluation measure memory instead of summarising.

LoRA touches only the language model. Gemma-4-E2B is multimodal, and its vision and audio towers
carry q_proj/v_proj layers of their own that an unscoped target list would silently adapt too.
"""
import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# The official full-precision release. The QAT checkpoint omits k_proj/v_proj/k_norm for the 20
# KV-shared layers, and vLLM's Gemma 4 loader requires them, which rules out fast vLLM rollouts
# for GRPO. Quantization happens after fine-tuning instead.
BASE = "google/gemma-4-E2B-it"
class CompletionLogitsTrainer(SFTTrainer):
    """Compute the LM head only where there is loss.

    Gemma's vocabulary has 262,144 entries. At a 6k-token context the full logits tensor is ~3 GB
    in bf16 and twice that when upcast for cross-entropy, which does not fit a 32 GB card beside
    the activations. But loss falls only on the completion -- a few hundred tokens of notes or
    summary -- so logits for the transcript positions are computed and immediately thrown away.
    logits_to_keep takes the positions directly, so the model applies its own final softcap to
    exactly the logits that matter and nothing else.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        assert labels.shape[0] == 1, "positions are gathered per sequence; keep batch size 1"
        # Logit at position t predicts token t+1.
        positions = (labels[0, 1:] != -100).nonzero().squeeze(-1)
        out = model(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                    logits_to_keep=positions, use_cache=False)
        logits = out.logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, labels[0, positions + 1], reduction="sum")
        denom = num_items_in_batch if num_items_in_batch is not None else positions.numel()
        loss = loss / denom
        return (loss, out) if return_outputs else loss


TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def load(rows_path, split_path, synth_repeat=1):
    heldout = set(json.load(open(split_path))["heldout"])
    train, evald = [], []
    for line in open(rows_path, encoding="utf-8"):
        r = json.loads(line)
        ex = {"prompt": r["messages"][:-1], "completion": r["messages"][-1:],
              "kind": r["kind"], "session": r["session"]}
        if r["session"] in heldout:
            evald.append(ex)
        else:
            # A session yields one synthesis row but ~7 notes rows, so the summary step is 12% of
            # the data. The first run learned notes well and summaries not at all (it echoed the
            # prompt's formatting rules back as summary points). Repeating synthesis rows rebalances
            # the two tasks without inventing any new targets.
            train.extend([ex] * (synth_repeat if r["kind"] == "synthesis" else 1))
    return train, evald


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--rows", default="data/train/gold_rows.jsonl")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--out", default="runs/sft/gemma4-e2b-lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--max-steps", type=int, default=-1, help="for a smoke test")
    ap.add_argument("--synth-repeat", type=int, default=1, help="repeat synthesis rows N times")
    args = ap.parse_args()

    train, evald = load(args.rows, args.split, args.synth_repeat)
    print(f"train rows {len(train)} ({len({x['session'] for x in train})} sessions), "
          f"eval rows {len(evald)} ({len({x['session'] for x in evald})} sessions)")

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation="sdpa")

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        max_length=args.max_length,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="epoch" if args.max_steps < 0 else "no",
        save_strategy="epoch" if args.max_steps < 0 else "no",
        save_total_limit=3,
        report_to="none",
        completion_only_loss=True,
        dataset_num_proc=4,
    )
    peft = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules=TARGETS, task_type="CAUSAL_LM")
    trainer = CompletionLogitsTrainer(model=model, args=cfg, processing_class=tok, peft_config=peft,
                         train_dataset=Dataset.from_list(train),
                         eval_dataset=Dataset.from_list(evald))
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(os.path.join(args.out, "final"))
    tok.save_pretrained(os.path.join(args.out, "final"))


if __name__ == "__main__":
    main()
