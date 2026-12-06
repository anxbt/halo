"""Run the one-pass Token Diet GRPO recipe with checkpointed development probes."""

import json
import logging
import math
import os
import time
from importlib import import_module
from importlib.metadata import version
from inspect import signature
from pathlib import Path

import torch
import torch._dynamo.config as dynamo
from train_smoke import fingerprint
from transformers import TrainerCallback

from halo.entrypoints.script import with_distributed_teardown
from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.unwrapping import base_transformers_model
from halo.weight_sync.parity_probe import resolve_parity_probe_mode
from scripts.training.grpo import online

logger = logging.getLogger(__name__)
MAX_STEPS = 1300
TRAIN_QUESTIONS = 2600
EVAL_STEPS = (0, 100, 250, 500, 750, 1000, 1250, MAX_STEPS)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_eval_hook(spec):
    module, separator, function = spec.partition(":")
    if not separator or not module or not function:
        raise ValueError("TD_EVAL_HOOK must have the form module:function")
    hook = getattr(import_module(module), function)
    signature(hook).bind(None, 0, Path("."))
    return hook


def trainer_versions():
    return {name: version(name) for name in ("torch", "transformers", "trl", "accelerate", "peft", "math-verify")}


class StopBeforeFirstStep(Exception):
    """Exit Trainer after a checkpoint at step zero."""


class FullAudit(TrainerCallback):
    def __init__(self, run_dir, eval_hook):
        self.run_dir = run_dir
        self.eval_hook = eval_hook
        self.stop_file = run_dir / "STOP_REQUESTED"
        self.trainer = None
        self.started = time.monotonic()
        self.step_start = self.started
        self.step_seconds = 0.0
        self.start_digest = ""
        self.checkpoint_step = None
        self.stop_kind = self.stop_reason = None
        self.evaluated_steps = []
        self.versions = trainer_versions()

    def progress(self, step, phase):
        return {
            "global_step": step,
            "max_steps": MAX_STEPS,
            "checkpoint_step": self.checkpoint_step,
            "phase": phase,
            "elapsed_s": round(time.monotonic() - self.started, 3),
            "stop_kind": self.stop_kind,
            "stop_reason": self.stop_reason,
        }

    def report(self, step, phase):
        save_json(self.run_dir / "progress.json", self.progress(step, phase))

    def on_train_begin(self, args, state, control, model, **kwargs):
        backend = effective_attn_implementation(base_transformers_model(model).config)
        if backend != "flex_attention":
            raise RuntimeError(f"Expected trainer FlexAttention, got {backend!r}")
        if state.global_step != 0 or state.max_steps != MAX_STEPS:
            raise RuntimeError(f"Expected fresh steps 0..{MAX_STEPS}, got {state.global_step}..{state.max_steps}")
        self.start_digest, count = fingerprint(model)
        logger.info("[full] trainer_versions=%s trainable_parameters=%d", self.versions, count)
        self._evaluate(0)
        if self.stop_kind:
            self.report(0, "checkpointing")
            # Trainer enters its first epoch even if on_train_begin sets should_training_stop.
            self.trainer._save_checkpoint(model, trial=None)
            self._record_checkpoint(args, 0)
            self.on_train_end(args, state, control, model)
            raise StopBeforeFirstStep(self.stop_reason)
        self.report(0, "training")

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_start = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        self.step_seconds = time.monotonic() - self.step_start
        self._observe_budget()
        if step in EVAL_STEPS or self.stop_kind:
            control.should_save = True
        if self.stop_kind:
            control.should_training_stop = True
        self.report(step, "checkpointing" if control.should_save else "training")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        for key in ("loss", "grad_norm", "train_loss"):
            if key in logs and not math.isfinite(float(logs[key])):
                raise RuntimeError(f"Step {state.global_step} has non-finite {key}={logs[key]}")
        event = {**logs, "global_step": state.global_step, "optimizer_step_s": round(self.step_seconds, 3)}
        with (self.run_dir / "training-metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        self._record_checkpoint(args, step)
        if step in EVAL_STEPS:
            self._evaluate(step)
        else:
            self._observe_budget()
        if self.stop_kind:
            control.should_training_stop = True
        self.report(step, "training")

    def on_train_end(self, args, state, control, model, **kwargs):
        step = state.global_step
        if self.checkpoint_step != step:
            raise RuntimeError(f"Step {step} has no completed checkpoint")
        if step != MAX_STEPS and not self.stop_kind:
            raise RuntimeError(f"Full training ended at step {step} without a stop request")
        end_digest, trainable = fingerprint(model)
        if not self.stop_kind and (
            end_digest == self.start_digest
            or not self.trainer.first_push_verified
            or tuple(self.evaluated_steps) != EVAL_STEPS
        ):
            raise RuntimeError("Full training requires changed adapters, rollout parity, and every development probe")
        audit = {
            **self.progress(step, "finished"),
            "train_questions": TRAIN_QUESTIONS,
            "trainable_parameters": trainable,
            "start_digest": self.start_digest,
            "end_digest": end_digest,
            "rollout_weight_parity": self.trainer.first_push_verified,
            "evaluated_steps": self.evaluated_steps,
            "versions": self.versions,
        }
        save_json(self.run_dir / "audit-full.json", audit)
        self.report(step, "finished")
        logger.info(
            "[full] step=%d elapsed_s=%.3f stop_kind=%s reason=%s",
            step,
            audit["elapsed_s"],
            self.stop_kind,
            self.stop_reason,
        )

    def _evaluate(self, step):
        self._observe_budget()
        if self.stop_kind:
            return
        self.report(step, "evaluation")
        started = time.monotonic()
        if self.trainer._last_loaded_step != step:
            with torch.no_grad():
                self.trainer.vllm_generation.sync_weights()
            self.trainer._last_loaded_step = step
        self._observe_budget()
        if self.stop_kind:
            return
        reason = self.eval_hook(self.trainer, step, self.run_dir)
        self._observe_budget()
        if not self.stop_kind:
            self.evaluated_steps.append(step)
            if reason is not None:
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("TD_EVAL_HOOK must return a nonempty stop reason or None")
                self.stop_kind, self.stop_reason = "quality", reason
        logger.info("[full] development_step=%d elapsed_s=%.3f", step, time.monotonic() - started)

    def _record_checkpoint(self, args, step):
        path = Path(args.output_dir) / f"checkpoint-{step}" / "trainer_state.json"
        if not path.is_file():
            raise RuntimeError(f"Trainer did not publish {path}")
        self.checkpoint_step = step
        self.report(step, "checkpointing")

    def _observe_budget(self):
        if self.stop_kind or not self.stop_file.exists():
            return
        reason = "budget stop requested"
        try:
            signal = json.loads(self.stop_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            signal = None
        if isinstance(signal, dict) and isinstance(signal.get("reason"), str) and signal["reason"].strip():
            reason = signal["reason"]
        self.stop_kind, self.stop_reason = "budget", reason


def main():
    if resolve_parity_probe_mode() != "raise":
        raise RuntimeError("Set HALO_WEIGHT_SYNC_PARITY_PROBE=raise for full training")
    dynamo.suppress_errors = False
    dynamo.fail_on_recompile_limit_hit = True
    run_dir = Path(os.environ["TD_RUN_DIR"])
    audit = FullAudit(run_dir, load_eval_hook(os.environ["TD_EVAL_HOOK"]))
    audit.report(0, "starting")
    run_trainer = online.run_trainer

    def audited_run(trainer, context, **kwargs):
        if context.resume_checkpoint is not None or trainer.args.world_size != 1:
            raise RuntimeError("The full recipe requires a fresh run with exactly one trainer rank")
        count = len(trainer.train_dataset)
        if count != TRAIN_QUESTIONS:
            raise RuntimeError(f"After rendering, expected {TRAIN_QUESTIONS} training rows and found {count}")
        if Path(trainer.args.output_dir).resolve() != (run_dir / "checkpoints").resolve():
            raise ValueError("Set output_dir to TD_RUN_DIR/checkpoints")
        audit.trainer = trainer
        trainer.add_callback(audit)
        try:
            return run_trainer(trainer, context, **kwargs)
        except StopBeforeFirstStep as stop:
            trainer.cleanup_ep()
            logger.info("[full] Stopped before the first optimizer step: %s", stop)

    online.run_trainer = audited_run
    try:
        with_distributed_teardown(online.main)()
    finally:
        online.run_trainer = run_trainer


if __name__ == "__main__":
    main()
