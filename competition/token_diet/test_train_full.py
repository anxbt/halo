"""Test full-run checkpoint and evaluation control without constructing the trainer."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import train_full
from transformers import TrainerControl, TrainerState


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setattr(train_full, "trainer_versions", lambda: {})
    monkeypatch.setattr(train_full, "fingerprint", lambda model: ("digest", 7))
    monkeypatch.setattr(train_full, "base_transformers_model", lambda model: model)
    monkeypatch.setattr(train_full, "effective_attn_implementation", lambda config: config)

    def make(step, reason=None):
        state = TrainerState(global_step=step, max_steps=train_full.MAX_STEPS)
        args = SimpleNamespace(output_dir=tmp_path / "checkpoints")
        events = []

        def evaluate(trainer, step, run_dir):
            assert trainer._last_loaded_step == step
            assert run_dir == tmp_path
            if step > 0:
                assert (args.output_dir / f"checkpoint-{step}/trainer_state.json").is_file()
            events.append(f"evaluate-{step}")
            return reason

        def save_checkpoint(model, trial):
            filename = Path(args.output_dir) / f"checkpoint-{state.global_step}" / "trainer_state.json"
            filename.parent.mkdir(parents=True)
            filename.write_text(json.dumps({"global_step": state.global_step}))
            events.append(f"save-{state.global_step}")

        audit = train_full.FullAudit(tmp_path, evaluate)
        audit.trainer = SimpleNamespace(
            _last_loaded_step=step - 1,
            first_push_verified=step > 0,
            vllm_generation=SimpleNamespace(sync_weights=lambda: events.append(f"sync-{state.global_step}")),
            _save_checkpoint=save_checkpoint,
        )
        return audit, args, state, TrainerControl(), SimpleNamespace(config="flex_attention"), events

    return make


def test_quality_probe_checkpoints_before_weight_sync_and_stops(launch, tmp_path):
    audit, args, state, control, model, events = launch(250, "confirmed development stop")
    audit.on_step_end(args, state, control)
    assert control.should_save and not control.should_training_stop
    assert json.loads((tmp_path / "progress.json").read_text())["checkpoint_step"] is None
    audit.trainer._save_checkpoint(model, None)
    audit.on_save(args, state, control)
    assert events == ["save-250", "sync-250", "evaluate-250"]
    assert control.should_training_stop
    audit.on_train_end(args, state, control, model)
    result = json.loads((tmp_path / "audit-full.json").read_text())
    assert result["checkpoint_step"] == result["global_step"] == 250
    assert result["stop_kind"] == "quality" and result["stop_reason"] == "confirmed development stop"


@pytest.mark.parametrize("step", [0, 100])
def test_budget_stop_checkpoints_and_skips_evaluation(launch, tmp_path, step):
    audit, args, state, control, model, events = launch(step)
    (tmp_path / "STOP_REQUESTED").write_text('{"reason":"budget guard elapsed"}')
    if step == 0:
        with pytest.raises(train_full.StopBeforeFirstStep, match="budget guard elapsed"):
            audit.on_train_begin(args, state, control, model)
    else:
        audit.on_step_end(args, state, control)
        assert control.should_training_stop and control.should_save
        audit.trainer._save_checkpoint(model, None)
        audit.on_save(args, state, control)
        audit.on_train_end(args, state, control, model)
    assert events == [f"save-{step}"]
    result = json.loads((tmp_path / "audit-full.json").read_text())
    assert result["checkpoint_step"] == result["global_step"] == step
    assert result["stop_kind"] == "budget" and result["stop_reason"] == "budget guard elapsed"


def test_budget_stop_during_sync_skips_baseline(launch, tmp_path):
    audit, args, state, control, model, events = launch(0)
    audit.trainer.vllm_generation.sync_weights = lambda: (tmp_path / "STOP_REQUESTED").touch()
    with pytest.raises(train_full.StopBeforeFirstStep):
        audit.on_train_begin(args, state, control, model)
    assert events == ["save-0"]


def test_step_metrics_reject_nonfinite_loss(launch, tmp_path):
    audit, args, state, control, _, _ = launch(1)
    audit.on_step_end(args, state, control)
    audit.on_log(args, state, control, logs={"loss": 0.2, "grad_norm": 0.03})
    with pytest.raises(RuntimeError, match="non-finite loss"):
        audit.on_log(args, state, control, logs={"loss": float("nan")})
    event = json.loads((tmp_path / "training-metrics.jsonl").read_text())
    assert event["global_step"] == 1 and event["loss"] == 0.2
    assert event["optimizer_step_s"] >= 0
