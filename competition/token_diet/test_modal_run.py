"""Offline checks for the production budget, data and progress gates."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modal_run as run


class ProductionGuards(unittest.TestCase):
    def test_shape_and_budget(self):
        peak_runtime = run.STARTUP_LIMIT + run.FULL_GPU_TIMEOUT + run.RELEASE_MARGIN
        self.assertLess(peak_runtime * run.FULL_RATE + 1, run.FULL_CAP_USD)
        out = Path("/vol/runs/test")
        command = run.full_trainer_cmd(out)
        self.assertEqual(command[-1], "--max_steps=1300")
        self.assertIn("/workspace/competition/token_diet/grpo-full.yaml", command)
        self.assertNotIn("--enforce-eager", run.server_cmd())
        self.assertIn("--max_steps=12", run.trainer_cmd(out, False))
        self.assertIn("--max_steps=13", run.trainer_cmd(out, True))

    def test_evaluation_reads_a_saved_checkpoint_with_the_production_recipe(self):
        out = Path("/vol/runs/evaluation")
        checkpoint = Path("/vol/runs/training/checkpoints/checkpoint-250")
        command = run.full_trainer_cmd(out, checkpoint=checkpoint)
        self.assertIn("/workspace/competition/token_diet/eval_checkpoint.py", command)
        self.assertIn("/workspace/competition/token_diet/grpo-full.yaml", command)
        self.assertIn(f"--output_dir={out / 'checkpoints'}", command)
        self.assertIn(f"--resume_from_checkpoint={checkpoint}", command)

    def test_early_stop_requires_a_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            audit = {"global_step": 0, "max_steps": 1300, "checkpoint_step": 0, "stop_kind": "budget"}
            (out / "audit-full.json").write_text(json.dumps(audit))
            with self.assertRaises(RuntimeError):
                run.full_outcome(out)
            cp = out / "checkpoints/checkpoint-0"
            cp.mkdir(parents=True)
            (cp / "trainer_state.json").write_text('{"global_step":0}')
            self.assertEqual(run.full_outcome(out)["status"], "stopped")
            audit["stop_kind"] = None
            (out / "audit-full.json").write_text(json.dumps(audit))
            with self.assertRaises(RuntimeError):
                run.full_outcome(out)

    def test_unchanged_hardware_utilization_cannot_keep_stalled_work_alive(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "generation_counter", return_value=1), \
                patch.object(run.time, "monotonic") as now:
            now.return_value = 0
            out = Path(tmp)
            watch = run.FullProgress(out)
            watch.sample("training")
            now.return_value = 590
            (out / "dev-progress.json").write_text('{"step":0,"completed":7}')
            self.assertEqual(watch.sample("training")["no_progress_s"], 0)
            now.return_value = 1191
            with self.assertRaises(TimeoutError):
                watch.sample("training")

    def test_tampered_input_fails_before_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / run.FULL_RECEIPT).write_text(json.dumps({"file_sha256": {"train-2600.jsonl": "wrong"}}))
            (out / "train-2600.jsonl").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "receipt"):
                run.verify_full_data(out)


if __name__ == "__main__":
    unittest.main()
