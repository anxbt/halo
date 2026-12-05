"""Run Halo online GRPO with checks for the bounded Modal smoke test."""

import hashlib
import json
import logging
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch._dynamo.config as dynamo
from transformers import TrainerCallback

from halo.entrypoints.script import with_distributed_teardown
from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.unwrapping import base_transformers_model
from scripts.training.grpo import online

logger = logging.getLogger(__name__)


def fingerprint(model):
    params = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not params or any(
        ".lora_" not in name or not set(name.split(".")) & {"q_proj", "k_proj", "v_proj", "o_proj"}
        for name, _ in params
    ):
        raise RuntimeError("The smoke test requires trainable attention LoRA parameters only")
    digest = hashlib.sha256()
    for name, value in params:
        data = value.detach().cpu().contiguous()
        if not torch.isfinite(data).all():
            raise RuntimeError(f"Non-finite adapter parameter {name}")
        digest.update(name.encode())
        digest.update(data.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest(), sum(value.numel() for _, value in params)


class SmokeAudit(TrainerCallback):
    def __init__(self, trainer, resumed):
        self.trainer = trainer
        self.resumed = resumed
        self.audit_dir = Path(os.environ["TD_RUN_DIR"])
        self.started = 0.0
        self.step_times = []
        self.start_digest = self.first_update_digest = ""

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        backend = effective_attn_implementation(base_transformers_model(model).config)
        if backend != "flex_attention":
            raise RuntimeError(f"Expected trainer FlexAttention, got {backend!r}")
        expected = 12 if self.resumed else 0
        if state.global_step != expected or state.max_steps != (13 if self.resumed else 12):
            raise RuntimeError(f"Unexpected smoke step range: {state.global_step}..{state.max_steps}")
        self.start_digest, count = fingerprint(model)
        if self.resumed:
            prior = json.loads((self.audit_dir / "audit-train.json").read_text())
            if self.start_digest != prior["end_digest"] or not optimizer.state:
                raise RuntimeError("Resume did not restore the step-12 adapter and optimizer")
        logger.info("[smoke] trainable_parameters=%s start_step=%s", count, state.global_step)

    def on_step_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, model, **kwargs):
        duration = time.monotonic() - self.started
        self.step_times.append(duration)
        if len(self.step_times) == 1:
            self.first_update_digest, _ = fingerprint(model)
        logger.info("[smoke] optimizer_step=%s elapsed_s=%.3f", state.global_step, duration)

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "grad_norm"):
            if logs and key in logs and not math.isfinite(float(logs[key])):
                raise RuntimeError(f"Step {state.global_step} has non-finite {key}={logs[key]}")

    def on_train_end(self, args, state, control, model, **kwargs):
        expected = 1 if self.resumed else 12
        if len(self.step_times) != expected or state.global_step != state.max_steps:
            raise RuntimeError(f"Smoke ended after {state.global_step} optimizer steps")
        end_digest, trainable = fingerprint(model)
        if end_digest == self.start_digest or not self.trainer.first_push_verified:
            raise RuntimeError("Smoke requires a changed adapter and a verified rollout weight push")
        audit = {
            "global_step": state.global_step, "trainable_parameters": trainable,
            "start_digest": self.start_digest, "end_digest": end_digest,
            "first_update_changed_adapter": self.first_update_digest != self.start_digest,
            "seconds_per_step": self.step_times, "rollout_weight_parity": True,
            "checkpoint_weights_and_optimizer_restored": self.resumed,
        }
        if not self.resumed:
            audit.update(
                warm_mean_seconds=statistics.mean(self.step_times[1:]),
                warm_median_seconds=statistics.median(self.step_times[1:]),
                cap_probe=self._probe_long_backward(model),
            )
        path = self.audit_dir / ("audit-resume.json" if self.resumed else "audit-train.json")
        path.write_text(json.dumps(audit, indent=2) + "\n")

    def _probe_long_backward(self, model):
        """Exercise the same chunked token log-prob backward path at the declared length cap."""
        prompt = self.trainer.train_dataset[0]["prompt"]
        sample = self.trainer.processing_class.encode(prompt, add_special_tokens=False)
        prompt_length, completion_length = 4096, self.trainer.args.max_completion_length
        if not sample or completion_length != 8192:
            raise RuntimeError("Invalid token input or completion cap for the backward probe")
        context_length = prompt_length + completion_length
        tokens = (sample * ((context_length + len(sample) - 1) // len(sample)))[:context_length]
        ids = torch.tensor([tokens], device=self.trainer.args.device)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        with self.trainer.compute_loss_context_manager():
            logps, _, _ = self.trainer._get_per_token_logps_and_entropies(
                model, ids, torch.ones_like(ids), completion_length,
            )
            loss = -logps.float().mean()
        self.trainer.accelerator.backward(loss)
        norms = torch.stack([
            value.grad.detach().float().norm()
            for value in model.parameters() if value.requires_grad and value.grad is not None
        ])
        if not torch.isfinite(loss) or not torch.isfinite(norms).all() or not (norms > 0).any():
            raise RuntimeError("At-cap backward did not produce finite, nonzero adapter gradients")
        model.zero_grad(set_to_none=True)
        return {
            "prompt_tokens": prompt_length, "completion_tokens": completion_length,
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        }


def main():
    if os.environ.get("HALO_WEIGHT_SYNC_PARITY_PROBE") != "raise":
        raise RuntimeError("Set HALO_WEIGHT_SYNC_PARITY_PROBE=raise for the smoke test")
    dynamo.suppress_errors = False
    dynamo.fail_on_recompile_limit_hit = True
    run_trainer = online.run_trainer

    def audited_run(trainer, context, **kwargs):
        trainer.add_callback(SmokeAudit(trainer, context.resume_checkpoint is not None))
        return run_trainer(trainer, context, **kwargs)

    online.run_trainer = audited_run
    try:
        with_distributed_teardown(online.main)()
    finally:
        online.run_trainer = run_trainer


if __name__ == "__main__":
    main()
