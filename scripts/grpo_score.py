"""Train-only difficulty pilot or deterministic validation/test evaluation."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel

from src.common import causal_model, seed_everything, tokenizer_for
from src.math_task import answer, correct, math_prompt
from src.metrics import gsm_gold, pred_number, num_equal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["pilot", "val", "test"])
    p.add_argument("--model", default="outputs/math_sft_merged")
    p.add_argument("--adapter")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.out.exists() or min(a.draws, a.max_new, a.limit or 1) < 1 or a.limit == 0:
        p.error("Use a new output file and positive sizes")
    pilot = a.split == "pilot"
    if pilot and a.adapter:
        p.error("Profile the initial Math SFT checkpoint")
    seed_everything(a.seed)
    source = Path("data/math_train.jsonl" if pilot else "data/math_val.jsonl")
    rows = (load_dataset("openai/gsm8k", "main", split="test") if a.split == "test"
            else [json.loads(s) for s in source.open(encoding="utf8")])
    limit = a.limit or {"val":len(rows), "test":200, "pilot":128}[a.split]
    indices = list(range(len(rows)))
    if pilot:
        random.Random(a.seed).shuffle(indices)
    draws = a.draws if pilot else 1
    total = min(limit, len(rows)) * draws
    print(f"[{a.split}] Loading {a.model}; {total} generations planned", flush=True)
    tok = tokenizer_for(a.model)
    model = causal_model(a.model)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.to("cuda").eval()
    start = time.perf_counter()
    records = []
    completed = 0
    last_update = start
    for i in indices[:limit]:
        row = rows[i]
        gold = row["gold"] if "gold" in row else gsm_gold(row["answer"])
        ids = tok.apply_chat_template(math_prompt(row["question"]), tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt").to("cuda")
        hits = strict = tokens = 0
        for _ in range(a.draws if pilot else 1):
            with torch.inference_mode():
                seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new,
                                     do_sample=pilot, use_cache=True, pad_token_id=tok.pad_token_id,
                                     **({"temperature":1., "top_p":1., "top_k":0} if pilot else {}))
            generated = seq[0, ids.shape[1]:]
            text = tok.decode(generated, skip_special_tokens=True)
            hits += correct(answer(text), gold)
            strict += num_equal(pred_number(text), gold)
            tokens += generated.numel()
            completed += 1
            now = time.perf_counter()
            if completed in (1, total) or now - last_update >= 30:
                eta = (now - start) * (total - completed) / completed
                print(f"[{a.split}] {completed}/{total} generations | elapsed {(now-start)/60:.1f} min | ETA {eta/60:.1f} min", flush=True)
                last_update = now
        records.append({"index":i, "hits":hits, "legacy_hits":strict, "tokens":tokens})
    report = {"split":a.split, "model":a.model, "adapter":a.adapter, "draws":a.draws if pilot else 1,
              "max_new":a.max_new, "seed":a.seed, "n":len(records), "seconds":time.perf_counter()-start,
              "tokens":sum(r["tokens"] for r in records), "rows":records}
    if pilot:
        report["train_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        for key in ("hits","legacy_hits"):
            report[key+"_accuracy"] = sum(r[key] for r in records)/len(records)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print(f"[{a.split}] Saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
