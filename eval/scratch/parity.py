import json, glob, sys, time
r = [json.loads(l) for l in open("data/train/gold_rows.jsonl")]
msgs = next(x for x in r if x["kind"] == "notes")["messages"][:-1]
mode = sys.argv[1]
if mode == "vllm":
    from vllm import LLM, SamplingParams
    RAW = json.load(open(glob.glob("/home/luigi/.cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots/*/config.json")[0]))["text_config"]
    def fix(cfg):
        t = getattr(cfg, "text_config", None)
        for c in (cfg, t):
            if c is not None: c.allow_global_per_layer_attribute_access = True
        if t is not None:
            for k, v in RAW.items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    try: setattr(t, k, v)
                    except Exception: pass
        return cfg
    llm = LLM(model="google/gemma-4-E2B-it", max_model_len=8192, gpu_memory_utilization=0.5, hf_overrides=fix, limit_mm_per_prompt={"image":0,"audio":0})
    t0 = time.time(); out = llm.chat([msgs], SamplingParams(max_tokens=200, temperature=0))[0].outputs[0]
    print("TIME", round(time.time()-t0,2), "TOKENS", len(out.token_ids)); print("TEXT", out.text)
    t0 = time.time(); outs = llm.chat([msgs]*16, SamplingParams(max_tokens=400, temperature=0.9, top_p=0.95))
    n = sum(len(o.outputs[0].token_ids) for o in outs); print("BATCH16 tok/s", round(n/(time.time()-t0)))
else:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
    m = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B-it", dtype=torch.bfloat16, device_map="cuda:0")
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda:0")
    t0 = time.time(); o = m.generate(**enc, max_new_tokens=200, do_sample=False)
    new = o[0][enc["input_ids"].shape[1]:]
    print("TIME", round(time.time()-t0,2), "TOKENS", len(new)); print("TEXT", tok.decode(new, skip_special_tokens=True))
