"""S1 LoRA SFT on Modal: gpt-oss-20b under EP2 on 2x H100, variants A (attention r4) and B (attention + experts r8).

Usage (from halo-private/):
  MODAL_PROFILE=anubrat23 modal run --detach competition/token_diet_scala_sft/modal_sft_scala.py --variants A,B
--max-steps N runs a short smoke into a -smoke dir. SFT_DATA overrides the dataset path. Checkpoints land on
the `token-diet` volume under runs/scala-sft-<variant>-r<rank>/, with that run's .yaml config and .log beside it.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

WORK = Path("/workspace")
HERE = Path(__file__).resolve().parent if modal.is_local() else WORK / "competition/token_diet_scala_sft"
ROOT = HERE.parents[1]
CACHE = "/mnt/pilot-hf-cache"  # hf-cache volume, holds unsloth/gpt-oss-20b-BF16 at the pinned revision
DATA = "/data/sft_curated.jsonl"
CONFIG = WORK / "competition/token_diet_scala_sft/sft-scala-lora.yaml"
DEFAULT_DATA = ROOT.parent / "token-diet/scala-data/runs/stream-train1150-20261209-162408/curated/sft_curated.jsonl"

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
# A: attention-only, standard PEFT adapter saves (merged later for serving).
# B: attention + native grouped expert LoRA (rank a multiple of 8), merged servable weights at every save.
VARIANTS = {
    "A": {"lora_r": 4, "lora_alpha": 8, "lora_target_modules": ATTENTION, "merge_expert_lora_on_save": False},
    "B": {"lora_r": 8, "lora_alpha": 16, "lora_target_modules": ATTENTION + ["gate_up_proj", "down_proj"],
          "merge_expert_lora_on_save": True},
}

app = modal.App("token-diet-scala-sft")
image = modal.Image.from_dockerfile(ROOT / "competition/token_diet/Dockerfile.modal",
                                    context_dir=ROOT / "competition/token_diet", ignore=lambda p: True)
if modal.is_local():
    for folder in ["halo", "scripts", "jinja-templates"]:
        image = image.add_local_dir(ROOT / folder, remote_path=str(WORK / folder), ignore=["**/__pycache__/**", "**/*.pyc"])
    image = image.add_local_file(HERE / "sft-scala-lora.yaml", remote_path=str(CONFIG))
    image = image.add_local_file(Path(os.environ.get("SFT_DATA", DEFAULT_DATA)), remote_path=DATA)
cache = modal.Volume.from_name("hf-cache")
results = modal.Volume.from_name("token-diet")


@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024), timeout=3 * 3600,
              startup_timeout=600, retries=0, single_use_containers=True, volumes={CACHE: cache, "/vol": results})
def train(variant: str, max_steps: int = 0) -> dict:
    import yaml  # noqa: PLC0415 - in the trainer image only, not in the local modal env

    spec = VARIANTS[variant]
    out = Path(f"/vol/runs/scala-sft-{variant}-r{spec['lora_r']}" + ("-smoke" if max_steps else ""))
    # Config and log sit beside output_dir: Halo refuses a non-empty output_dir unless resuming.
    run_cfg, log = out.with_suffix(".yaml"), out.with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text()) | spec | {"output_dir": str(out)}
    if max_steps:
        cfg |= {"max_steps": max_steps, "save_steps": max_steps, "eval_steps": max_steps}
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME=CACHE, HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
               PYTHONPATH=str(WORK), TMPDIR="/tmp")
    # tee: the log streams to `modal app logs` while the run is live and lands on the volume at the end.
    cmd = f"torchrun --nproc_per_node=2 scripts/training/sft.py {run_cfg} 2>&1 | tee {log}"
    proc = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=WORK, env=env)
    results.commit()
    state = sorted(out.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    evals = [h for h in json.loads(state[-1].read_text())["log_history"] if "eval_loss" in h] if state else []
    tail = log.read_text().splitlines()[-30:]
    return {"variant": variant, "returncode": proc.returncode, "evals": evals,
            "checkpoints": [p.parent.name for p in state], "log_tail": tail}


@app.local_entrypoint()
def main(variants: str = "A,B", max_steps: int = 0):
    names = variants.split(",")
    for res in train.map(names, [max_steps] * len(names), return_exceptions=True):
        if isinstance(res, Exception):
            print("run failed:", res)
            continue
        print(f"=== {res['variant']} exit={res['returncode']} checkpoints={res['checkpoints']}")
        for e in res["evals"]:
            print(f"  step {e['step']:>3}  eval_loss {e['eval_loss']:.4f}")
        if res["returncode"]:
            print("\n".join(res["log_tail"]))
