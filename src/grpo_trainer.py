"""Single-device grouped rollouts for the pinned TRL 0.26.2 trainer."""
import random
from collections import Counter

import torch
from transformers import TrainerCallback
from trl import GRPOTrainer

from .math_task import answer, correct


class PolicyMonitor(TrainerCallback):
    def __init__(self, model):
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n}
        if not self.params:
            raise ValueError("No trainable LoRA tensors")
        self.initial = {n: p.detach().clone() for n, p in self.params.items()}
        self.metrics = {}

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        norms = [p.grad.detach().float().norm() for p in self.params.values() if p.grad is not None]
        self.metrics["policy/lora_grad_norm_after_clip"] = torch.stack(norms).norm().item() if norms else 0.

    def on_step_end(self, args, state, control, **kwargs):
        norms = [(p.detach() - self.initial[n]).float().norm() for n, p in self.params.items()]
        self.metrics["policy/lora_delta_l2"] = torch.stack(norms).norm().item()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs.update(self.metrics)


class GroupTrainer(GRPOTrainer):
    def __init__(self, *args, generation_chunk=1, retries=0, dynamic=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes != 1:
            raise ValueError("Group collection requires one GPU")
        self.chunk = generation_chunk
        self.dynamic = dynamic
        self.retries = retries
        self.rng = random.Random(self.args.seed)
        self.cost = Counter()

    def _generate_single_turn(self, prompts):
        # Standard text generation in TRL returns lists, no sampling logprobs or extra fields.
        prompt_ids, completions = [], []
        for i in range(0, len(prompts), self.chunk):
            ids, seqs, logps, extra = super()._generate_single_turn(prompts[i:i+self.chunk])
            if logps is not None or extra:
                raise RuntimeError("Unexpected generation backend")
            prompt_ids.extend(ids)
            completions.extend(seqs)
        return prompt_ids, completions, None, {}

    def _generate_and_score_completions(self, inputs):
        if len(inputs) != self.num_generations or any(r["prompt"] != inputs[0]["prompt"] for r in inputs):
            raise ValueError("Expected one complete prompt group")
        for attempt in range(1 + (self.retries if self.dynamic else 0)):
            batch = super()._generate_and_score_completions(inputs)
            texts = self.processing_class.batch_decode(batch["completion_ids"], skip_special_tokens=True)
            preds = [answer(s) for s in texts]
            hits = sum(correct(p, inputs[0]["gold"]) for p in preds)
            effective = bool(batch["advantages"].ne(0).any().item())
            # Numerical residue in a mean can occur even for identical floating rewards.
            effective = effective and bool(batch["advantages"].max() != batch["advantages"].min())
            self.cost.update(groups=1, completions=len(preds), extracted=sum(p is not None for p in preds),
                             tokens=int(batch["num_items_in_batch"]), all_correct=int(hits == len(preds)),
                             all_wrong=int(hits == 0), effective=int(effective), retries=int(attempt > 0))
            if effective or not self.dynamic:
                break
            if attempt == self.retries:
                # Empty slot: no reward or KL term, bounded work even on an all-zero pool.
                batch["completion_mask"].zero_()
                self.cost["empty_slots"] += 1
                break
            row = self.train_dataset[self.rng.randrange(len(self.train_dataset))]
            inputs = [dict(row) for _ in inputs]
        c = self.cost
        for key in ("all_correct", "all_wrong", "effective"):
            self._metrics["train"]["groups/" + key + "_fraction"] = [c[key] / c["groups"]]
        self._metrics["train"]["groups/zero_variance_fraction"] = [1 - c["effective"] / c["groups"]]
        self._metrics["train"]["sampling/extraction_rate"] = [c["extracted"] / c["completions"]]
        for key in ("groups", "completions", "tokens", "retries", "empty_slots"):
            self._metrics["train"]["sampling/" + key] = [c[key]]
        return batch
