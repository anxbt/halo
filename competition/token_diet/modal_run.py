"""Bounded, same-host Modal smoke test for the Token Diet online-GRPO recipe."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import modal

WORK = Path("/workspace")
CODE = WORK / "competition/token_diet"
HERE = Path(__file__).resolve().parent if modal.is_local() else CODE
ROOT = HERE.parents[1]
CACHE = "/mnt/pilot-hf-cache"
RUNS = Path("/vol/runs")
MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
SMOKE_SHA256 = "501f46c8016f0bc8cd2a7b1fc080a686f549acfa171f253ad3965f9d99b70de5"
SITE = Path("/opt/serve/lib/python3.12/site-packages")
SERVE_PYTHON = "/opt/serve/bin/python"
PRICE_PER_HOUR = 10.68
PREFLIGHT = "token-diet-cpu-preflight"
app = modal.App("token-diet-halo-smoke")
image = modal.Image.from_dockerfile(HERE / "Dockerfile.modal", context_dir=HERE, ignore=lambda p: True)
image = image.run_commands(
    "python3 -m pip install --no-deps --no-cache-dir "
    "'math-verify==0.9.0' 'latex2sympy2_extended==1.11.0' 'antlr4-python3-runtime==4.13.2' 'loguru==0.7.3'"
)
if modal.is_local():
    for folder in ["halo", "scripts"]:
        image = image.add_local_dir(ROOT / folder, remote_path=str(WORK / folder), ignore=["**/__pycache__/**", "**/*.pyc"])
    image = image.add_local_dir(HERE, remote_path=str(CODE),
                                ignore=lambda p: not (p.suffix in {".py", ".yaml"} or p.name == "smoke.jsonl"))
cache = modal.Volume.from_name("hf-cache")
results = modal.Volume.from_name("token-diet")


def environment():
    return dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME=CACHE, HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
                CUDA_DEVICE_ORDER="PCI_BUS_ID", NCCL_SOCKET_IFNAME="=lo", GLOO_SOCKET_IFNAME="lo",
                VLLM_GROUP_HOST="127.0.0.1", VLLM_HOST_IP="127.0.0.1",
                HALO_WEIGHT_SYNC_PARITY_PROBE="raise")


def server_env():
    env = environment()
    libs = [SITE / "torch/lib", *sorted((SITE / "nvidia").glob("*/lib"))]
    # Retain the host's injected GPU driver search path, keeping trainer Python wheels out.
    inherited = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and "python" not in p]
    env.update(PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat",
               LD_LIBRARY_PATH=":".join([*(str(p) for p in libs), *inherited]),
               VLLM_NCCL_SO_PATH=str(SITE / "nvidia/nccl/lib/libnccl.so.2"),
               VLLM_USE_V2_MODEL_RUNNER="1", VLLM_SERVER_DEV_MODE="1", VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
               OMP_NUM_THREADS="1")
    return env


def check_dataset():
    digest = hashlib.sha256((CODE / "smoke.jsonl").read_bytes()).hexdigest()
    if digest != SMOKE_SHA256:
        raise ValueError(f"Smoke data hash mismatch: {digest}")


def check_cache():
    snapshot = Path(CACHE) / "hub/models--unsloth--gpt-oss-20b-BF16/snapshots" / REVISION
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    for name in sorted(set(index["weight_map"].values()) | {"tokenizer.json", "config.json"}):
        if not (snapshot / name).is_file():
            raise FileNotFoundError(snapshot / name)
    return snapshot


@app.function(image=image, cpu=2, memory=8192, timeout=480, retries=0, volumes={CACHE: cache},
              single_use_containers=True, name=PREFLIGHT)
def cpu_preflight():
    check_dataset()
    snapshot = check_cache()
    subprocess.run(["python3", str(CODE / "check_rewards.py"), "--tokenizer-json", str(snapshot / "tokenizer.json")],
                   cwd=WORK, env=dict(environment(), PYTHONPATH=str(WORK)), check=True, timeout=120)
    sample_run = Path("/tmp/token-diet-recipe-check")
    for resume in (False, True):
        cmd = trainer_cmd(sample_run, resume)
        args = cmd[cmd.index(str(CODE / "train_smoke.py")) + 1:]
        subprocess.run(["python3", str(CODE / "check_recipe.py"), *args], cwd=WORK,
                       env=dict(environment(), PYTHONPATH=str(WORK)), check=True, timeout=120)
    server_check = (
        "import vllm,vllm.envs,torch,transformers; "
        "r=vllm.envs.environment_variables['VLLM_HALO_PATCHES'](); "
        "assert vllm.__version__ == '0.32.0' and r.startswith('0.32.0|') and 'vllm_layerwise_reload_patch' in r,r; "
        "print('server:',torch.__version__,transformers.__version__,r,flush=True); "
        "from vllm.entrypoints.cli.main import main"
    )
    subprocess.run([SERVE_PYTHON, "-c", server_check], cwd="/tmp", env=server_env(), check=True, timeout=120)
    return {"cache": REVISION, "dataset": SMOKE_SHA256, "server_version": "0.32.0"}


def server_cmd():
    return [SERVE_PYTHON, "-m", "vllm.entrypoints.cli.main", "serve", MODEL, "--revision", REVISION,
            "--tokenizer-revision", REVISION, "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16",
            "--max-model-len", "12288", "--max-num-seqs", "16", "--gpu-memory-utilization", "0.88",
            "--max-num-batched-tokens", "12288", "--seed", "42", "--moe-backend", "triton",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
            "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
            "--weight-transfer-config", '{"backend":"nccl"}']


def trainer_cmd(out, resume):
    cmd = ["python3", "-m", "torch.distributed.run", "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
           "--nnodes=1", "--nproc_per_node=1", str(CODE / "train_smoke.py"), str(CODE / "grpo.yaml"),
           f"--output_dir={out / 'checkpoints'}", f"--max_steps={13 if resume else 12}"]
    if resume:
        cmd.append(f"--resume_from_checkpoint={out / 'checkpoints/checkpoint-12'}")
    return cmd


def gpu_stats():
    csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=5)
    items = []
    for row in csv.splitlines():
        uuid, name, util, used, total = (item.strip() for item in row.split(","))
        items.append(dict(uuid=uuid, name=name, utilization_pct=int(util), used_mib=int(used), total_mib=int(total)))
    return items


def stop_group(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def start_child(cmd, cwd, env, log):
    with log.open("xb") as output:
        return subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)


def log_tail(path):
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 1400))
        return stream.read().decode(errors="replace").strip()


def save_status(out, **status):
    target = out / "status.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    tmp.replace(target)
    print(json.dumps(status), flush=True)
    results.commit()


# Startup and execution ceilings together fit one hour; no warm/idle containers.
@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024),
              timeout=3150, startup_timeout=420, retries=0, max_containers=1, single_use_containers=True,
              volumes={CACHE: cache, "/vol": results})
def smoke(run_id, git_head, remaining_seconds=3000):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,90}", run_id) or not 0 < remaining_seconds <= 3000:
        raise ValueError("Invalid smoke run ID or remaining time")
    started = time.monotonic()
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    phase = "startup"
    server = trainer = None
    last_heartbeat = -100
    log = out / "server.log"

    def tick():
        nonlocal last_heartbeat
        elapsed = time.monotonic() - started
        if elapsed > remaining_seconds:
            raise TimeoutError("Reached the smoke compute time limit")
        if server and server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}: {log_tail(out / 'server.log')}")
        if elapsed - last_heartbeat < 30:
            return
        last_heartbeat = elapsed
        event = {"phase": phase, "elapsed_s": round(elapsed, 1), "compute_usd": round(elapsed * PRICE_PER_HOUR / 3600, 3),
                 "gpus": gpu_stats(), "tail": log_tail(log)[-500:]}
        with (out / "heartbeat.jsonl").open("a") as file:
            print(json.dumps(event), file=file)
        print("[heartbeat]", json.dumps(event), flush=True)
        results.commit()

    try:
        check_dataset()
        check_cache()
        devices = gpu_stats()
        if len(devices) != 2 or any("H100" not in g["name"] for g in devices):
            raise RuntimeError(f"Expected two H100 GPUs, received {devices}")
        t_env = dict(environment(), PYTHONPATH=str(WORK), CUDA_VISIBLE_DEVICES=devices[0]["uuid"], TD_RUN_DIR=str(out),
                     TORCH_LOGS="recompiles")
        s_env = dict(server_env(), CUDA_VISIBLE_DEVICES=devices[1]["uuid"])
        (out / "grpo.yaml").write_bytes((CODE / "grpo.yaml").read_bytes())
        commands = {"server": server_cmd(), "phase1": trainer_cmd(out, False), "resume": trainer_cmd(out, True)}
        info = {"git_head": git_head, "dataset_sha256": SMOKE_SHA256, "model": MODEL, "revision": REVISION,
                "gpus": devices, "command": commands,
                "image": os.environ.get("MODAL_IMAGE_ID"), "task": os.environ.get("MODAL_TASK_ID")}
        (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        save_status(out, status="running", phase=phase)
        server = start_child(commands["server"], "/tmp", s_env, log)
        while True:
            tick()
            if time.monotonic() - started > 720:
                raise TimeoutError(f"vLLM failed its 12-minute startup window: {log_tail(log)}")
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=2) as health:
                    if health.status == 200:
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(2)
        with urlopen("http://127.0.0.1:8000/server_info?config_format=json", timeout=60) as response:
            server_info = response.read()
        if b"0.32.0|" not in server_info or b"vllm_layerwise_reload_patch" not in server_info:
            raise RuntimeError("Server lacks the release build's weight-reload identity")
        for phase, filename in [("phase1", "trainer-12.log"), ("resume", "trainer-resume.log")]:
            if phase == "resume" and not (out / "checkpoints/checkpoint-12/trainer_state.json").is_file():
                raise RuntimeError("Phase 1 returned without checkpoint-12/trainer_state.json")
            save_status(out, status="running", phase=phase)
            log = out / filename
            trainer = start_child(commands[phase], WORK, t_env, log)
            while trainer.poll() is None:
                tick()
                time.sleep(2)
            if trainer.returncode:
                raise RuntimeError(f"{phase} exited with {trainer.returncode}: {log_tail(log)}")
            stop_group(trainer)
            trainer = None
        first = json.loads((out / "audit-train.json").read_text())
        resumed = json.loads((out / "audit-resume.json").read_text())
        if (first["global_step"] != 12 or resumed["global_step"] != 13 or
                resumed["start_digest"] != first["end_digest"] or not resumed["checkpoint_weights_and_optimizer_restored"]):
            raise RuntimeError("Checkpoint/restore audits do not match the requested phase boundaries")
        status = dict(status="completed", run=run_id, phase=phase, elapsed_s=round(time.monotonic() - started, 2))
        save_status(out, **status)
        return status
    except BaseException as exc:
        save_status(out, status="failed", phase=phase, reason=str(exc))
        raise
    finally:
        stop_group(trainer)
        stop_group(server)


@app.local_entrypoint()
def main(run_id: str = "", preflight_only: bool = True, remaining_seconds: int = 3000):
    if os.environ.get("MODAL_PROFILE") != "anubrat23":
        raise ValueError("Set MODAL_PROFILE=anubrat23 before launching")
    print("CPU preflight:", cpu_preflight.remote(), flush=True)
    if not preflight_only:
        if not run_id:
            raise ValueError("Choose a unique run_id for the GPU test")
        revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        print(smoke.remote(run_id, revision, remaining_seconds), flush=True)
