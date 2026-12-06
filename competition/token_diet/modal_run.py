"""Bounded, same-host Modal jobs for the Token Diet online-GRPO experiment."""
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path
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
FULL_RATE = 2 * 0.001192 + 12 * 0.0000131 + 192 * 0.00000222
FULL_CAP_USD = 180
STARTUP_LIMIT = 420
RELEASE_MARGIN = 120
CHECKPOINT_MARGIN = 600
# Leave $1 for CPU preflight/controller overhead. Charge elapsed time from before GPU dispatch.
FULL_MAX_SECONDS = int((FULL_CAP_USD - 1) / FULL_RATE)
FULL_GPU_TIMEOUT = FULL_MAX_SECONDS - STARTUP_LIMIT - RELEASE_MARGIN
FULL_LEDGER_KEY = "token-diet-2600-one-pass"
FULL_RECEIPT = "production_data_receipt.json"
FULL_FILES = {"train-2600.jsonl": 2600, "dev.jsonl": 599, "dev-100.jsonl": 100}
SMALLMATH_SHA256 = "c8be27b317c584a0233e589df45aa9b702ea95660e74794e7cba1b6a7a41a322"
SMALLMATH_SEEDS = (101, 202, 303)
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
                                ignore=lambda p: not (p.suffix in {".py", ".yaml"} or p.name in
                                                       {*FULL_FILES, FULL_RECEIPT, "smoke.jsonl", "smallmath.jsonl"}))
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


def verify_full_data(directory):
    receipt = json.loads((directory / FULL_RECEIPT).read_text())
    ids = {}
    for filename, count in FULL_FILES.items():
        data = (directory / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["file_sha256"][filename]:
            raise ValueError(f"{filename} differs from the committed receipt")
        rows = [json.loads(line) for line in data.splitlines()]
        ids[filename] = {(row["source"], row["problem_id"]) for row in rows}
        if len(rows) != count or len(ids[filename]) != count:
            raise ValueError(f"{filename} must contain {count} distinct questions")
    if ids["train-2600.jsonl"] & ids["dev.jsonl"] or not ids["dev-100.jsonl"] <= ids["dev.jsonl"]:
        raise ValueError("Invalid overlap between training and development sets")
    return receipt


def verify_smallmath(directory):
    if hashlib.sha256((directory / "smallmath.jsonl").read_bytes()).hexdigest() != SMALLMATH_SHA256:
        raise ValueError("SmallMath questions do not match the frozen manifest")


def check_cache():
    snapshot = Path(CACHE) / "hub/models--unsloth--gpt-oss-20b-BF16/snapshots" / REVISION
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    for name in sorted(set(index["weight_map"].values()) | {"tokenizer.json", "config.json"}):
        if not (snapshot / name).is_file():
            raise FileNotFoundError(snapshot / name)
    return snapshot


@app.function(image=image, cpu=2, memory=8192, timeout=480, retries=0, volumes={CACHE: cache},
              single_use_containers=True, name=PREFLIGHT)
def cpu_preflight(full_run=False):
    check_dataset()
    snapshot = check_cache()
    subprocess.run(["python3", str(CODE / "check_rewards.py"), "--tokenizer-json", str(snapshot / "tokenizer.json")],
                   cwd=WORK, env=dict(environment(), PYTHONPATH=str(WORK)), check=True, timeout=120)
    sample_run = Path("/tmp/token-diet-recipe-check")
    if full_run:
        receipt = verify_full_data(CODE)
        dataset_hash = receipt["file_sha256"]["train-2600.jsonl"]
        commands = [full_trainer_cmd(sample_run)]
        validator, script = "check_full_recipe.py", "train_full.py"
    else:
        dataset_hash = SMOKE_SHA256
        commands = [trainer_cmd(sample_run, resume) for resume in (False, True)]
        validator, script = "check_recipe.py", "train_smoke.py"
    env = dict(environment(), PYTHONPATH=str(WORK))
    if full_run:
        env["TD_EVAL_HOOK"] = "dev_eval:evaluate"
    for cmd in commands:
        args = cmd[cmd.index(str(CODE / script)) + 1:]
        subprocess.run(["python3", str(CODE / validator), *args], cwd=WORK,
                       env=env, check=True, timeout=120)
    server_check = (
        "import vllm,vllm.envs,torch,transformers; "
        "r=vllm.envs.environment_variables['VLLM_HALO_PATCHES'](); "
        "assert vllm.__version__ == '0.32.0' and r.startswith('0.32.0|') and 'vllm_layerwise_reload_patch' in r,r; "
        "print('server:',torch.__version__,transformers.__version__,r,flush=True); "
        "from vllm.entrypoints.cli.main import main"
    )
    subprocess.run([SERVE_PYTHON, "-c", server_check], cwd="/tmp", env=server_env(), check=True, timeout=120)
    return {"cache": REVISION, "dataset": dataset_hash, "server_version": "0.32.0"}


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


def full_trainer_cmd(out, *, checkpoint=None):
    script = "eval_checkpoint.py" if checkpoint else "train_full.py"
    command = ["python3", "-m", "torch.distributed.run", "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
               "--nnodes=1", "--nproc_per_node=1", str(CODE / script), str(CODE / "grpo-full.yaml"),
               f"--output_dir={out / 'checkpoints'}", "--max_steps=1300"]
    if checkpoint:
        command.append(f"--resume_from_checkpoint={checkpoint}")
    return command


def gpu_stats():
    csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=5)
    items = []
    for row in csv.splitlines():
        uuid, name, util, used, total = (item.strip() for item in row.split(","))
        items.append({"uuid": uuid, "name": name, "utilization_pct": int(util), "used_mib": int(used), "total_mib": int(total)})
    return items


def stop_group(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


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
    print(json.dumps(status), flush=True)  # noqa: T201
    results.commit()


def read_progress(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def generation_counter():
    try:
        with urlopen("http://127.0.0.1:8000/metrics", timeout=2) as response:
            lines = response.read().decode().splitlines()
        counts = [float(line.split()[1]) for line in lines
                  if re.match(r"^vllm:generation_tokens_total(?:\{|\s)", line)]
        return sum(counts) if counts else None
    except (URLError, TimeoutError):
        return None


class FullProgress:
    def __init__(self, out):
        self.out = out
        self.previous = self.tokens = None
        self.advanced_at = time.monotonic()

    def sample(self, phase):
        progress = read_progress(self.out / "progress.json")
        dev = read_progress(self.out / "dev-progress.json")
        tokens = generation_counter() if phase == "training" else None
        marker = (phase, progress.get("phase"), progress.get("global_step"), progress.get("checkpoint_step"),
                  dev.get("phase"), dev.get("step"), dev.get("fold"), dev.get("completed"))
        now = time.monotonic()
        if marker != self.previous or (tokens is not None and tokens != self.tokens):
            self.previous = marker
            self.advanced_at = now
        if tokens is not None:
            self.tokens = tokens
        idle = now - self.advanced_at
        if phase == "training" and idle >= 600 and progress.get("phase") not in {"checkpoint", "checkpointing"}:
            raise TimeoutError(f"No training, rollout, or evaluation progress in {idle:.0f}s")
        if phase == "training" and idle >= 1200:
            raise TimeoutError(f"Checkpoint has made no observable progress in {idle:.0f}s")
        return {"progress": progress, "dev": dev, "server_tokens": tokens, "no_progress_s": round(idle)}


def full_outcome(out):
    audit = json.loads((out / "audit-full.json").read_text())
    step = audit["global_step"]
    if audit["max_steps"] != 1300 or not isinstance(step, int) or not 0 <= step <= 1300:
        raise RuntimeError("Full training audit has an invalid optimizer step")
    stop_kind = audit.get("stop_kind")
    if step < 1300 and stop_kind not in {"budget", "quality"}:
        raise RuntimeError(f"Trainer ended at {step}/1300 without an audited stop")
    checkpoint = out / f"checkpoints/checkpoint-{step}"
    state = read_progress(checkpoint / "trainer_state.json")
    if audit["checkpoint_step"] != step or state.get("global_step") != step:
        raise RuntimeError(f"Missing a committed, matching step-{step} checkpoint")
    return {"status": "completed" if step == 1300 and not stop_kind else "stopped",
            "global_step": step, "target_steps": 1300, "stop_kind": stop_kind,
            "reason": audit.get("stop_reason"), "checkpoint": str(checkpoint)}


# Startup and execution ceilings together fit one hour; no warm/idle containers.
@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024),
              timeout=3150, startup_timeout=420, retries=0, max_containers=1, single_use_containers=True,
              volumes={CACHE: cache, "/vol": results})
def smoke(run_id, git_head, remaining_seconds=3000):
    if not 0 < remaining_seconds <= 3000:
        raise ValueError("Invalid smoke run ID or remaining time")
    return run_training(run_id, git_head, remaining_seconds)


@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024),
              timeout=FULL_GPU_TIMEOUT, startup_timeout=STARTUP_LIMIT, retries=0,
              max_containers=1, single_use_containers=True, volumes={CACHE: cache, "/vol": results})
def full_gpu(run_id, git_head, nonce):
    ledger = modal.Dict.from_name("token-diet-training-budgets")
    allocation = ledger.get(FULL_LEDGER_KEY)
    if not allocation or (allocation["run_id"], allocation["git_head"], allocation["nonce"]) != (run_id, git_head, nonce):
        raise ValueError("Full allocation does not match its budget reservation")
    if not ledger.put(FULL_LEDGER_KEY + ":started", {"run_id": run_id, "at": time.time()}, skip_if_exists=True):
        raise RuntimeError("This allocation already started; interrupted inputs need explicit spend reconciliation")
    available = min(FULL_GPU_TIMEOUT - 60, allocation["deadline_utc"] - time.time() - RELEASE_MARGIN)
    if available <= CHECKPOINT_MARGIN:
        raise TimeoutError("Too little authorized time remains after startup")
    return run_training(run_id, git_head, available, allocation=allocation)


def verify_checkpoint_eval(source_run, step):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,90}", source_run) or step <= 0:
        raise ValueError("Provide a valid source run and positive checkpoint step")
    source = RUNS / source_run
    checkpoint = source / "checkpoints" / f"checkpoint-{step}"
    if read_progress(checkpoint / "trainer_state.json").get("global_step") != step:
        raise ValueError(f"Checkpoint {step} has no matching trainer state")
    manifest = json.loads((source / "manifest.json").read_text())
    if (manifest["command"]["server"] != server_cmd()
            or (source / "grpo-full.yaml").read_bytes() != (CODE / "grpo-full.yaml").read_bytes()
            or (source / FULL_RECEIPT).read_bytes() != (CODE / FULL_RECEIPT).read_bytes()):
        raise ValueError("Evaluation must match the original server, recipe, and dataset receipt")
    return checkpoint


@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024),
              timeout=1450, startup_timeout=STARTUP_LIMIT, retries=0,
              max_containers=1, single_use_containers=True, volumes={CACHE: cache, "/vol": results})
def checkpoint_eval(run_id, git_head, source_run, step):
    checkpoint = verify_checkpoint_eval(source_run, step)
    return run_training(run_id, git_head, 1390, checkpoint=checkpoint)


@app.function(image=image, gpu="H100!:2", cpu=(12, 12), memory=(192 * 1024, 192 * 1024),
              timeout=6500, startup_timeout=STARTUP_LIMIT, retries=0,
              max_containers=1, single_use_containers=True, volumes={CACHE: cache, "/vol": results})
def smallmath_eval(run_id, git_head, source_run, step):
    verify_smallmath(CODE)
    checkpoint = verify_checkpoint_eval(source_run, step)
    return run_training(run_id, git_head, 6420, checkpoint=checkpoint, smallmath=True)


def run_training(run_id, git_head, remaining_seconds, *, allocation=None, checkpoint=None, smallmath=False):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,90}", run_id):
        raise ValueError("Invalid run ID")
    started = time.monotonic()
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    phase = "startup"
    server = trainer = None
    last_heartbeat = -100
    log = out / "server.log"
    watch = FullProgress(out) if allocation or checkpoint else None

    def tick():
        nonlocal last_heartbeat
        elapsed = time.monotonic() - started
        if elapsed >= remaining_seconds:
            raise TimeoutError("Reached the authorized compute time limit")
        if allocation and elapsed >= remaining_seconds - CHECKPOINT_MARGIN and not (out / "STOP_REQUESTED").exists():
            temporary = out / "budget-stop.tmp"
            temporary.write_text(json.dumps({"reason": "budget"}) + "\n")
            temporary.replace(out / "STOP_REQUESTED")
            print("Requested a checkpoint before the compute allocation expires", flush=True)  # noqa: T201
        if server and server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}: {log_tail(out / 'server.log')}")
        if elapsed - last_heartbeat < 30:
            return
        last_heartbeat = elapsed
        event = {"phase": phase, "elapsed_s": round(elapsed, 1), "compute_usd": round(elapsed * PRICE_PER_HOUR / 3600, 3),
                 "tail": log_tail(log)[-500:]}
        try:
            event["gpus"] = gpu_stats()
        except subprocess.TimeoutExpired:
            if not checkpoint:
                raise
            event["gpu_stats_error"] = "nvidia-smi timed out"
        if watch:
            event.update(watch.sample(phase))
        if allocation:
            event["dispatch_to_now_usd_upper"] = round((time.time() - allocation["dispatch_utc"]) * FULL_RATE, 4)
            event["remaining_s"] = max(0, int(remaining_seconds - elapsed))
        with (out / "heartbeat.jsonl").open("a") as file:
            print(json.dumps(event), file=file)
        print("[heartbeat]", json.dumps(event), flush=True)  # noqa: T201
        results.commit()

    try:
        receipt = verify_full_data(CODE) if allocation or checkpoint else None
        if not receipt:
            check_dataset()
        check_cache()
        devices = gpu_stats()
        if len(devices) != 2 or any("H100" not in g["name"] for g in devices):
            raise RuntimeError(f"Expected two H100 GPUs, received {devices}")
        t_env = dict(environment(), PYTHONPATH=str(WORK), CUDA_VISIBLE_DEVICES=devices[0]["uuid"], TD_RUN_DIR=str(out),
                     TORCH_LOGS="recompiles")
        s_env = dict(server_env(), CUDA_VISIBLE_DEVICES=devices[1]["uuid"])
        commands = {"server": server_cmd()}
        if checkpoint:
            recipe = "grpo-full.yaml"
            t_env["TD_EVAL_CHECKPOINT"] = str(checkpoint)
            if smallmath:
                t_env["TD_SMALLMATH"] = "1"
            commands["evaluation"] = full_trainer_cmd(out, checkpoint=checkpoint)
            phases = [("evaluation", "evaluation.log")]
            (out / FULL_RECEIPT).write_bytes((CODE / FULL_RECEIPT).read_bytes())
        elif allocation:
            recipe = "grpo-full.yaml"
            t_env["TD_EVAL_HOOK"] = "dev_eval:evaluate"
            commands["training"] = full_trainer_cmd(out)
            phases = [("training", "trainer-full.log")]
            (out / FULL_RECEIPT).write_bytes((CODE / FULL_RECEIPT).read_bytes())
        else:
            recipe = "grpo.yaml"
            commands.update(phase1=trainer_cmd(out, False), resume=trainer_cmd(out, True))
            phases = [("phase1", "trainer-12.log"), ("resume", "trainer-resume.log")]
        (out / recipe).write_bytes((CODE / recipe).read_bytes())
        info = {"git_head": git_head, "dataset_sha256": receipt["file_sha256"]["train-2600.jsonl"] if receipt else SMOKE_SHA256,
                "model": MODEL, "revision": REVISION,
                "gpus": devices, "command": commands,
                "image": os.environ.get("MODAL_IMAGE_ID"), "task": os.environ.get("MODAL_TASK_ID")}
        if checkpoint:
            info["checkpoint"] = str(checkpoint)
        if smallmath:
            info.update(smallmath_sha256=SMALLMATH_SHA256, experiment_seeds=SMALLMATH_SEEDS)
        if allocation:
            info["budget"] = {k: v for k, v in allocation.items() if k != "nonce"}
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
        for phase, filename in phases:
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
        if checkpoint:
            summary = json.loads((out / "eval-summary.json").read_text())
            expected_questions = 600 if smallmath else FULL_FILES["dev.jsonl"]
            if summary["checkpoint"]["questions"] != expected_questions:
                raise RuntimeError("Evaluation did not score all questions")
            if smallmath and (tuple(summary["seed_values"]) != SMALLMATH_SEEDS
                              or summary["checkpoint"]["attempts"] != expected_questions * len(SMALLMATH_SEEDS)):
                raise RuntimeError("Evaluation did not score SmallMath with all three paired seeds")
            status = {"status": "completed", "evaluation": summary}
        elif allocation:
            status = full_outcome(out)
        else:
            first = json.loads((out / "audit-train.json").read_text())
            resumed = json.loads((out / "audit-resume.json").read_text())
            if (first["global_step"] != 12 or resumed["global_step"] != 13 or
                    resumed["start_digest"] != first["end_digest"] or not resumed["checkpoint_weights_and_optimizer_restored"]):
                raise RuntimeError("Checkpoint/restore audits do not match the requested phase boundaries")
            status = {"status": "completed"}
        status.update(run=run_id, phase=phase, elapsed_s=round(time.monotonic() - started, 2))
        save_status(out, **status)
        return status
    except BaseException as exc:
        save_status(out, status="failed", phase=phase, reason=str(exc))
        raise
    finally:
        stop_group(trainer)
        stop_group(server)


@app.local_entrypoint()
def main(run_id: str = "", preflight_only: bool = True, remaining_seconds: int = 3000, full_run: bool = False):
    if os.environ.get("MODAL_PROFILE") != "anubrat23":
        raise ValueError("Set MODAL_PROFILE=anubrat23 before launching")
    if full_run:
        local_receipt = verify_full_data(HERE)
    checks = cpu_preflight.remote(full_run)
    print("CPU preflight:", checks, flush=True)  # noqa: T201
    if not preflight_only:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,90}", run_id):
            raise ValueError("Choose a unique valid run_id before dispatch")
        revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        if not full_run:
            print(smoke.remote(run_id, revision, remaining_seconds), flush=True)  # noqa: T201
            return
        if local_receipt["file_sha256"]["train-2600.jsonl"] != checks["dataset"]:
            raise RuntimeError("The local and uploaded full training sets differ")
        ledger = modal.Dict.from_name("token-diet-training-budgets", create_if_missing=True)
        now = time.time()
        claim = {
            "run_id": run_id, "git_head": revision, "nonce": uuid.uuid4().hex, "dispatch_utc": now,
            "deadline_utc": now + FULL_MAX_SECONDS, "cap_usd": FULL_CAP_USD, "hourly_usd": FULL_RATE * 3600,
        }
        if not ledger.put(FULL_LEDGER_KEY, claim, skip_if_exists=True):
            previous = ledger.get(FULL_LEDGER_KEY)
            raise RuntimeError(f"Budget already reserved by {previous['run_id']}; reconcile its actual spend before retrying")
        call = full_gpu.spawn(run_id, revision, claim["nonce"])
        ledger.put(FULL_LEDGER_KEY + ":call", {"run_id": run_id, "function_call_id": call.object_id})
        print(f"GPU allocation {call.object_id}: /vol/runs/{run_id}", flush=True)  # noqa: T201
        result = call.get()
        print(result, flush=True)  # noqa: T201


@app.local_entrypoint()
def evaluate(run_id: str, source_run: str, step: int):
    if os.environ.get("MODAL_PROFILE") != "anubrat23":
        raise ValueError("Set MODAL_PROFILE=anubrat23 before launching")
    verify_full_data(HERE)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    call = checkpoint_eval.spawn(run_id, revision, source_run, step)
    print(f"Evaluation allocation {call.object_id}: /vol/runs/{run_id}", flush=True)  # noqa: T201
    print(call.get(), flush=True)  # noqa: T201


@app.local_entrypoint()
def evaluate_smallmath(run_id: str, source_run: str, step: int):
    if os.environ.get("MODAL_PROFILE") != "anubrat23":
        raise ValueError("Set MODAL_PROFILE=anubrat23 before launching")
    verify_full_data(HERE)
    verify_smallmath(HERE)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    call = smallmath_eval.spawn(run_id, revision, source_run, step)
    print(f"SmallMath allocation {call.object_id}: /vol/runs/{run_id}", flush=True)  # noqa: T201
    print(call.get(), flush=True)  # noqa: T201
