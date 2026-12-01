"""Single-GPU math GRPO. Run from the project root with python -m scripts.train_grpo."""
import argparse
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from datasets import Dataset
from trl import GRPOConfig

from src.common import causal_model, device_info, lora, save_meta, seed_everything, tokenizer_for
from src.grpo_trainer import GroupTrainer, PolicyMonitor
from src.math_task import answer_reward, format_reward, math_prompt
from src.monitoring import TrainingMonitorCallback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="outputs/math_sft_merged")
    p.add_argument("--out", default=None)
    p.add_argument("--run-name", default="")
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-completion-length", "--max-new", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--generation-chunk", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--save-steps", type=int, default=10)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--max-resamples", type=int, default=3)
    p.add_argument("--difficulty-profile", type=Path)
    p.add_argument("--matched-random", action="store_true", help="Size-matched pilot control")
    args = p.parse_args()
    if args.matched_random and not args.difficulty_profile:
        p.error("--matched-random requires a pilot profile")
    if (args.num_generations < 2 or args.accumulation % args.num_generations or
        min(args.generation_chunk, args.steps, args.save_steps, args.accumulation, args.max_completion_length) < 1 or
        not 0 < args.top_p <= 1 or args.temperature <= 0 or args.max_resamples < 0 or args.beta < 0 or args.learning_rate <= 0):
        p.error("Check sample counts, accumulation (multiple of G), steps and sampling parameters")
    name = args.run_name or datetime.now().strftime("grpo_%Y%m%d_%H%M%S_%f")
    out = Path(args.out or Path("outputs/grpo_trials") / name)
    seed_everything(args.seed)
    info = device_info()
    source = Path("data/math_train.jsonl")
    with source.open(encoding="utf8") as f:
        train = Dataset.from_list([json.loads(line) for line in f])
    if args.difficulty_profile:
        profile = json.loads(args.difficulty_profile.read_text(encoding="utf8"))
        if (profile["split"] != "pilot" or profile["train_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
                or profile["model"] != args.model):
            p.error("Difficulty profile does not match training data or base model")
        indices = [r["index"] for r in profile["rows"] if 0 < r["hits"] < profile["draws"]]
        if len(indices) < 2:
            p.error("Too few mixed-difficulty training prompts; increase pilot size or draws")
        if args.matched_random:
            indices = random.Random(args.seed).sample([r["index"] for r in profile["rows"]], len(indices))
        train = train.select(indices)
    train = train.map(lambda r: {"prompt": math_prompt(r["question"]), "gold":r["gold"]},
                      remove_columns=train.column_names)
    out.mkdir(parents=True, exist_ok=False)
    config = GRPOConfig(output_dir=str(out), max_steps=args.steps, learning_rate=args.learning_rate,
                        per_device_train_batch_size=1, gradient_accumulation_steps=args.accumulation,
                        generation_batch_size=args.num_generations, num_generations=args.num_generations,
                        temperature=args.temperature, top_p=args.top_p, max_completion_length=args.max_completion_length,
                        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                        logging_steps=1, save_strategy="steps", save_steps=args.save_steps, save_only_model=True,
                        report_to="none", use_vllm=False, beta=args.beta, bf16=info["bf16"], fp16=not info["bf16"],
                        disable_dropout=True, loss_type="grpo", optim="adamw_torch", seed=args.seed)
    trainer = GroupTrainer(model=causal_model(args.model), args=config, reward_funcs=[answer_reward, format_reward],
                           train_dataset=train, processing_class=tokenizer_for(args.model), peft_config=lora(),
                           generation_chunk=args.generation_chunk, retries=args.max_resamples, dynamic=args.dynamic)
    meta = {**vars(args), "difficulty_profile": str(args.difficulty_profile or ""), "model": args.model,
            "output_dir": str(out), "train_questions": len(train), "device":info}
    monitor = TrainingMonitorCallback("grpo_trials", name, metadata=meta)
    trainer.add_callback(PolicyMonitor(trainer.model))
    trainer.add_callback(monitor)
    save_meta(out, meta)
    result = trainer.train()
    trainer.save_model(str(out))
    monitor.finish()
    save_meta(out, {**meta, "monitor_dir":str(monitor.run_dir), "sampling":dict(trainer.cost),
                    "train_seconds":result.metrics["train_runtime"],
                    "peak_gib":torch.cuda.max_memory_allocated()/2**30})


if __name__ == "__main__":
    main()
