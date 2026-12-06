"""Score a saved Token Diet checkpoint with the original development protocol."""

import asyncio
import hashlib
import json
import os
from pathlib import Path

import torch
from dev_eval import DATA, generate, read_jsonl, row_key, score_summary, write_json, write_rows
from math_verify import parse, verify
from smallmath_report import SEEDS, summarize
from transformers import TrainerCallback

from halo.entrypoints.script import with_distributed_teardown
from halo.rewards.graders.token_diet import reference
from scripts.training.grpo import online


class EvaluationComplete(Exception):
    """Leave the Trainer before the first optimizer update."""


def compare(base, checkpoint, budget):
    base_rows = {row_key(row): row for row in base}
    scored_rows = {row_key(row): row for row in checkpoint}
    if len(base) != 599 or len(checkpoint) != 599 or len(base_rows) != 599 or base_rows.keys() != scored_rows.keys():
        raise RuntimeError("Evaluation and baseline must have the same 599 distinct IDs")
    gained = lost = 0
    for key, before in base_rows.items():
        after = scored_rows[key]
        if (before["seed"], before["prompt_tokens"]) != (after["seed"], after["prompt_tokens"]):
            raise RuntimeError(f"Baseline and checkpoint prompt settings differ for {key}")
        gained += after["correct"] and not before["correct"]
        lost += before["correct"] and not after["correct"]
    return {
        "token_budget": budget,
        "base": score_summary(base, budget),
        "checkpoint": score_summary(checkpoint, budget),
        "became_correct": gained,
        "became_incorrect": lost,
    }


class ScoreCheckpoint(TrainerCallback):
    def __init__(self, trainer, out, checkpoint, smallmath):
        self.trainer = trainer
        self.out = out
        self.checkpoint = checkpoint
        self.smallmath = smallmath

    def on_train_begin(self, args, state, control, **kwargs):
        step = int(self.checkpoint.name.removeprefix("checkpoint-"))
        if args.world_size != 1 or state.global_step != step:
            raise RuntimeError(f"Expected a single rank at recovered step {step}, got {state.global_step}")

        summary = self._evaluate_smallmath(step) if self.smallmath else self._evaluate_dev(step)
        summary.update(step=step, rollout_weight_parity=True, adapter_sha256=hashlib.sha256(
            (self.checkpoint / "adapter_model.safetensors").read_bytes()
        ).hexdigest())
        write_json(self.out / "eval-summary.json", summary)
        raise EvaluationComplete

    def _push_adapter(self):
        with torch.no_grad():
            self.trainer.vllm_generation.sync_weights()
        if not self.trainer.first_push_verified:
            raise RuntimeError("Saved adapter did not pass trainer-to-server weight parity")

    def _evaluate_dev(self, step):
        original_eval = self.checkpoint.parents[1] / "development"
        history = json.loads((original_eval / "history.json").read_text())
        baseline = history[0]
        base_rows = read_jsonl(original_eval / "step-0000-full.jsonl")
        budget = baseline["budget"]
        if baseline["step"] != 0 or score_summary(base_rows, budget) != baseline["full"]:
            raise RuntimeError("Saved base rows do not match the base development receipt")
        rows = read_jsonl(DATA / "dev.jsonl")
        if len({row_key(row) for row in rows}) != 599 or {row_key(row) for row in rows} != {
            row_key(row) for row in base_rows
        }:
            raise RuntimeError("Development questions do not match the original evaluation IDs")

        self._push_adapter()
        answers = asyncio.run(generate(self.trainer, rows, self.out, step, "full"))
        summary = compare(base_rows, answers, budget)
        write_rows(self.out / "eval-rows.jsonl", answers)
        return summary

    def _evaluate_smallmath(self, step):
        if self.trainer.first_push_verified:
            raise RuntimeError("SmallMath baseline needs an untouched rollout server")
        rows = read_jsonl(DATA / "smallmath.jsonl")
        levels = {row_key(row): row["level"] for row in rows}

        def evaluate_model(model, current_step):
            results = {}
            for seed in SEEDS:
                answers = asyncio.run(generate(
                    self.trainer, rows, self.out, current_step, f"{model}-{seed}",
                    experiment_seed=seed, score=score_smallmath,
                ))
                for row in answers:
                    row["level"] = levels[row_key(row)]
                write_rows(self.out / f"{model}-{seed}.jsonl", answers)
                results[seed] = answers
            return results

        base = evaluate_model("base", 0)
        self._push_adapter()
        checkpoint = evaluate_model("checkpoint", step)
        return summarize(base, checkpoint)


def score_smallmath(metadata, final, tokens, finish_reason):
    if finish_reason not in ("length", "stop"):
        raise ValueError(f"Unexpected SmallMath finish reason {finish_reason!r}")
    if finish_reason == "length" or not final.strip():
        return 0
    predicted = parse(final)
    return int(bool(predicted) and verify(reference(metadata["gold"]), predicted))


def main():
    out = Path(os.environ["TD_RUN_DIR"])
    checkpoint = Path(os.environ["TD_EVAL_CHECKPOINT"])
    run_trainer = online.run_trainer

    def evaluate(trainer, context, **kwargs):
        if not context.resume_checkpoint or Path(context.resume_checkpoint).resolve() != checkpoint.resolve():
            raise RuntimeError("Trainer was not pointed at the requested checkpoint")
        trainer.add_callback(ScoreCheckpoint(trainer, out, checkpoint, os.environ.get("TD_SMALLMATH") == "1"))
        try:
            run_trainer(trainer, context, **kwargs)
        except EvaluationComplete:
            trainer.cleanup_ep()
            return
        raise RuntimeError("Trainer finished without running the evaluation-only callback")

    online.run_trainer = evaluate
    try:
        with_distributed_teardown(online.main)()
    finally:
        online.run_trainer = run_trainer


if __name__ == "__main__":
    main()
