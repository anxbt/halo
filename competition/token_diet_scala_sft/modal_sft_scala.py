"""Scala LoRA training on Modal: SFT under EP2 on 2x H100 (variants A attention r4, B attention + experts r8), and
offline GRPO on 1x H200 (attention r4, no EP; the live KL reference pass outgrows 80 GB), and adaptive-thinking SFT
on 1x H200 (attention r4, no EP, rows up to 24k tokens; see sft-adaptive-scala-lora.yaml).

Usage (from halo-private/):
  MODAL_PROFILE=anubrat23 modal run --detach competition/token_diet_scala_sft/modal_sft_scala.py --variants A,B
  MODAL_PROFILE=anubrat23 modal run --detach competition/token_diet_scala_sft/modal_sft_scala.py --method grpo --arm base
  SFT_DATA=.../sft_adaptive.jsonl modal run --detach competition/token_diet_scala_sft/modal_sft_scala.py --method adaptive --variants B
GRPO is spawned, so it outlives the local client; follow it in W&B or `modal app logs`. One arm per `modal run`.
--max-steps N runs a short smoke into a -smoke dir. SFT_DATA / GRPO_DATA override the dataset paths. Runs land on
the `token-diet` volume under runs/<output_dir name>/, with that run's .yaml config and .log beside it.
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
CURATED = ROOT.parent / "token-diet/scala-data/runs/stream-train1150-20261209-162408/curated"
CONFIG = WORK / "competition/token_diet_scala_sft/sft-scala-lora.yaml"
GRPO_CONFIG = WORK / "competition/token_diet_scala_sft/offline-grpo-scala-lora.yaml"
ADAPTIVE_CONFIG = WORK / "competition/token_diet_scala_sft/sft-adaptive-scala-lora.yaml"

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
# A: attention-only, standard PEFT adapter saves (merged later for serving).
# B: attention + native grouped expert LoRA (rank a multiple of 8), merged servable weights at every save.
VARIANTS = {
    "A": {"lora_r": 4, "lora_alpha": 8, "lora_target_modules": ATTENTION, "merge_expert_lora_on_save": False},
    "B": {"lora_r": 8, "lora_alpha": 16, "lora_target_modules": ATTENTION + ["gate_up_proj", "down_proj"],
          "merge_expert_lora_on_save": True},
}
# Adaptive thinking: A as the YAML has it; B adds the expert adapters (r8: grouped expert LoRA needs a multiple of 8)
# and saves adapters only, so A and B checkpoints compare by eval loss before anything is merged.
ADAPTIVE_VARIANTS = {
    "A": {},
    "B": VARIANTS["B"] | {"merge_expert_lora_on_save": False, "output_dir": "/vol/runs/scala-sft-adaptive-B-r8"},
}
# Offline GRPO starting points: base, or SFT B step 20 (saved as merged weights, so it loads as a plain model and the
# live KL reference is that model with the new adapters off).
GRPO_ARMS = {
    "base": {"output_dir": "/vol/runs/scala-ogrpo-A-r4-len04"},
    "b20": {"model_name_or_path": "/vol/runs/scala-sft-B-r8/checkpoint-20", "model_revision": "main",
            "output_dir": "/vol/runs/scala-ogrpo-b20-r4-len04"},
}

app = modal.App("token-diet-scala-sft")
image = modal.Image.from_dockerfile(ROOT / "competition/token_diet/Dockerfile.modal",
                                    context_dir=ROOT / "competition/token_diet", ignore=lambda p: True)
if modal.is_local():
    for folder in ["halo", "scripts", "jinja-templates"]:
        image = image.add_local_dir(ROOT / folder, remote_path=str(WORK / folder), ignore=["**/__pycache__/**", "**/*.pyc"])
    image = image.add_local_file(HERE / CONFIG.name, remote_path=str(CONFIG))
    image = image.add_local_file(HERE / GRPO_CONFIG.name, remote_path=str(GRPO_CONFIG))
    image = image.add_local_file(HERE / ADAPTIVE_CONFIG.name, remote_path=str(ADAPTIVE_CONFIG))
    image = image.add_local_file(Path(os.environ.get("SFT_DATA", CURATED / "sft_curated.jsonl")),
                                 remote_path="/data/sft_curated.jsonl")
    image = image.add_local_file(Path(os.environ.get("GRPO_DATA", CURATED / "offline_grpo.jsonl")),
                                 remote_path="/data/offline_grpo.jsonl")
cache = modal.Volume.from_name("hf-cache")
results = modal.Volume.from_name("token-diet")


def _run(name: str, config: Path, overrides: dict, launcher: str, script: str, max_steps: int) -> dict:
    """Write the run's config beside its output_dir, launch it, and return its eval history and log tail."""
    import yaml  # noqa: PLC0415 - in the trainer image only, not in the local modal env

    cfg = yaml.safe_load(config.read_text()) | overrides
    out = Path(cfg["output_dir"] + ("-smoke" if max_steps else ""))
    # Config and log sit beside output_dir: Halo refuses a non-empty output_dir unless resuming.
    run_cfg, log = out.with_suffix(".yaml"), out.with_suffix(".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg["output_dir"] = str(out)
    if max_steps:
        cfg |= {"max_steps": max_steps, "save_steps": max_steps, "eval_steps": max_steps}
    # W&B only when the function carries the `wandb` Modal secret; otherwise off.
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb:
        cfg |= {"report_to": ["wandb"], "run_name": out.name}
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME=CACHE, HF_HUB_OFFLINE="1", PYTHONPATH=str(WORK),
               TMPDIR="/tmp", WANDB_PROJECT="token-diet-scala", WANDB_MODE="online" if use_wandb else "disabled")
    # tee: the log streams to `modal app logs` while the run is live and lands on the volume at the end.
    # GPU memory every 10 s beside the log, for the headroom check on long rows.
    cmd = (f"(nvidia-smi --query-gpu=memory.used --format=csv,noheader -l 10 > {out.with_suffix('.gpumem')} &); "
           f"{launcher} {script} {run_cfg} 2>&1 | tee {log}")
    proc = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=WORK, env=env)
    results.commit()
    state = sorted(out.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    evals = [h for h in json.loads(state[-1].read_text())["log_history"] if "eval_loss" in h] if state else []
    tail = log.read_text().splitlines()[-30:]
    return {"variant": name, "returncode": proc.returncode, "evals": evals,
            "checkpoints": [p.parent.name for p in state], "log_tail": tail}


@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024), timeout=3 * 3600,
              startup_timeout=600, retries=0, single_use_containers=True, volumes={CACHE: cache, "/vol": results})
def train(variant: str, max_steps: int = 0) -> dict:
    spec = VARIANTS[variant]
    overrides = spec | {"output_dir": f"/vol/runs/scala-sft-{variant}-r{spec['lora_r']}"}
    return _run(variant, CONFIG, overrides, "torchrun --nproc_per_node=2", "scripts/training/sft.py", max_steps)


@app.function(image=image, gpu="H200", cpu=(8, 8), memory=(128 * 1024, 128 * 1024), timeout=3 * 3600,
              startup_timeout=600, retries=0, single_use_containers=True, volumes={CACHE: cache, "/vol": results},
              secrets=[modal.Secret.from_name("wandb", required_keys=["WANDB_API_KEY"])])
def train_offline_grpo(arm: str, max_steps: int = 0) -> dict:
    return _run(f"ogrpo-{arm}", GRPO_CONFIG, GRPO_ARMS[arm], "python", "scripts/training/grpo/offline.py", max_steps)


@app.function(image=image, gpu="H200", cpu=(8, 8), memory=(128 * 1024, 128 * 1024), timeout=4 * 3600,
              startup_timeout=600, retries=0, single_use_containers=True, volumes={CACHE: cache, "/vol": results},
              secrets=[modal.Secret.from_name("wandb", required_keys=["WANDB_API_KEY"])])
def train_adaptive(variant: str, max_steps: int = 0) -> dict:
    return _run(f"adaptive-{variant}", ADAPTIVE_CONFIG, ADAPTIVE_VARIANTS[variant], "python",
                "scripts/training/sft.py", max_steps)


@app.function(image=image, cpu=(8, 8), memory=(64 * 1024, 64 * 1024), timeout=2 * 3600, retries=0,
              volumes={CACHE: cache, "/vol": results})
def merge(adapter_dir: str) -> dict:
    """Fold an adapter (attention + native expert LoRA: Halo's streaming merge) into the base, beside it as -merged."""
    out = adapter_dir.rstrip("/") + "-merged"
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME=CACHE, HF_HUB_OFFLINE="1", PYTHONPATH=str(WORK))
    cmd = (f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {adapter_dir} --output_dir {out} "
           f"2>&1 | tee {out}.log")
    proc = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=WORK, env=env)
    results.commit()
    files = sorted(p.name for p in Path(out).glob("*")) if Path(out).exists() else []
    return {"returncode": proc.returncode, "files": files, "log_tail": Path(f"{out}.log").read_text().splitlines()[-25:]}


def _report(res) -> None:
    if isinstance(res, Exception):
        print("run failed:", res)
        return
    print(f"=== {res['variant']} exit={res['returncode']} checkpoints={res['checkpoints']}")
    for e in res["evals"]:
        print(f"  step {e['step']:>3}  eval_loss {e['eval_loss']:.4f}")
    if res["returncode"]:
        print("\n".join(res["log_tail"]))


@app.local_entrypoint()
def main(method: str = "sft", variants: str = "A,B", max_steps: int = 0, arm: str = "base", adapter: str = ""):
    if method == "merge":
        res = merge.remote(adapter)
        print(f"exit={res['returncode']} files={res['files']}\n" + "\n".join(res["log_tail"]))
        return
    if method == "grpo":
        # spawn, not remote: a detached app keeps a spawned call running when the local client drops.
        print("spawned", arm, train_offline_grpo.spawn(arm, max_steps).object_id)
        return
    if method == "adaptive":
        # A smoke waits for its report; a full run is spawned so it outlives the local client.
        if max_steps:
            _report(train_adaptive.remote(variants, max_steps))
        else:
            print("spawned adaptive", variants, train_adaptive.spawn(variants).object_id)
        return
    names = variants.split(",")
    for res in train.map(names, [max_steps] * len(names), return_exceptions=True):
        _report(res)
