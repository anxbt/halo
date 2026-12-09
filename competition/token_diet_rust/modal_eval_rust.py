"""Single RTX-PRO-6000 (96 GB) Modal inference job for Multi-LCB Rust baseline evaluation.

Serves ``unsloth/gpt-oss-20b-BF16`` (pinned revision) once on vLLM and runs all requested
``(reasoning_effort, seed)`` passes back-to-back at high concurrency to saturate the GPU,
returning exact Harmony token_ids (analysis_tokens, final_tokens, total_tokens) and closing
cleanly with ``single_use_containers=True`` and a hard spend ceiling.

Launch:
  MODAL_PROFILE=anubrat23 uvx --from modal modal run competition/token_diet_rust/modal_eval_rust.py \
      --run-id rust-val100-base-01
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CACHE = "/mnt/pilot-hf-cache"
VOL_ROOT = Path("/vol/runs")
GPU = "RTX-PRO-6000"
CPU_CORES = 8
HOST_MIB = 96 * 1024
# Modal per-second rate (matches token-diet/pilot_modal.py)
HOURLY_USD = 3600 * (0.000942 + CPU_CORES * 0.0000131 + 96 * 0.00000222)
BUDGET_CAP_USD = 10.0
MAX_CONTEXT = 12288
MAX_COMPLETION = 8192
MAX_PROMPT = 4096
PINNED_DATE = "2026-12-07"
HERE = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' httpx",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": HF_CACHE, "HF_HUB_OFFLINE": "1"})
)
cache = modal.Volume.from_name("hf-cache")
results_vol = modal.Volume.from_name("token-diet")
app = modal.App("token-diet-rust-eval")


def _gpu_stats() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        name, util, used, total = [f.strip() for f in out.strip().splitlines()[0].split(",")]
        return {"gpu": name, "gpu_util_pct": int(util), "vram_used_mib": int(used), "vram_total_mib": int(total)}
    except Exception as exc:
        return {"gpu_error": str(exc)}


def _parse_harmony_channels(tokenizer: Any, token_ids: list[int]) -> dict[str, Any]:
    """Split native GPT-OSS Harmony completion token_ids into analysis vs. final channels."""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    analysis_hdr = encode("<|channel|>analysis<|message|>")
    direct_hdr = encode("<|channel|>final<|message|>")
    transition = encode("<|end|><|start|>assistant<|channel|>final<|message|>")
    end_id = tokenizer.convert_tokens_to_ids("<|return|>")
    special = set(tokenizer.all_special_ids)
    special.update(idx for idx, tok in tokenizer.added_tokens_decoder.items() if tok.special)

    total_tokens = len(token_ids)
    end_idx = total_tokens - 1 if token_ids and token_ids[-1] == end_id else total_tokens

    if token_ids[: len(direct_hdr)] == direct_hdr:
        final_ids = token_ids[len(direct_hdr) : end_idx]
        valid_final = bool(final_ids) and not any(t in special for t in final_ids)
        return {
            "total_tokens": total_tokens,
            "reasoning_tokens": 0,
            "final_tokens": len(final_ids),
            "reasoning_text": "",
            "final_text": tokenizer.decode(final_ids, skip_special_tokens=False) if valid_final else "",
            "valid_harmony": valid_final,
        }

    if token_ids[: len(analysis_hdr)] == analysis_hdr:
        a_start = len(analysis_hdr)
        stop = next((i for i in range(a_start, total_tokens) if token_ids[i] in special), total_tokens)
        analysis_ids = token_ids[a_start:stop]
        reasoning_text = tokenizer.decode(analysis_ids, skip_special_tokens=False)
        if token_ids[stop : stop + len(transition)] != transition:
            return {
                "total_tokens": total_tokens,
                "reasoning_tokens": len(analysis_ids),
                "final_tokens": 0,
                "reasoning_text": reasoning_text,
                "final_text": "",
                "valid_harmony": False,
            }
        f_start = stop + len(transition)
        final_ids = token_ids[f_start:end_idx]
        valid_final = bool(final_ids) and not any(t in special for t in final_ids)
        return {
            "total_tokens": total_tokens,
            "reasoning_tokens": len(analysis_ids),
            "final_tokens": len(final_ids),
            "reasoning_text": reasoning_text,
            "final_text": tokenizer.decode(final_ids, skip_special_tokens=False) if valid_final else "",
            "valid_harmony": valid_final,
        }

    return {
        "total_tokens": total_tokens,
        "reasoning_tokens": 0,
        "final_tokens": 0,
        "reasoning_text": "",
        "final_text": "",
        "valid_harmony": False,
    }


def _await_vllm_ready(proc: subprocess.Popen, log_path: Path, started: float) -> None:
    import httpx

    deadline = time.monotonic() + 15 * 60
    next_log = 0.0
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
                raise RuntimeError(f"vLLM exited ({proc.returncode})\n{tail}")
            try:
                if client.get("http://127.0.0.1:8000/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            now = time.monotonic()
            if now >= next_log:
                elapsed = now - started
                print(
                    f"[boot] elapsed_s={int(elapsed)} est_usd={elapsed * HOURLY_USD / 3600:.2f} gpu={_gpu_stats()}",
                    flush=True,
                )
                next_log = now + 30.0
            time.sleep(2.0)
    raise RuntimeError("vLLM startup exceeded 15 minutes")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=HOST_MIB,
    timeout=2400,
    startup_timeout=420,
    retries=0,
    max_containers=1,
    single_use_containers=True,
    volumes={HF_CACHE: cache, "/vol": results_vol},
)
def run_eval_remote(
    run_id: str,
    prompts: list[dict[str, Any]],
    efforts: list[str],
    seeds: list[int],
    concurrency: int = 64,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> dict[str, Any]:
    import httpx
    from transformers import AutoTokenizer

    started = time.monotonic()
    out_dir = VOL_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "vllm.log"
    progress_path = out_dir / "progress.json"

    # Verify pinned base snapshot is already cached offline.
    snapshot = Path(HF_CACHE) / "hub/models--unsloth--gpt-oss-20b-BF16/snapshots" / REVISION
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(f"Expected cached base snapshot at {snapshot}")

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    dynamic_date = 'strftime_now("%Y-%m-%d")'
    if dynamic_date in (tokenizer.chat_template or ""):
        tokenizer.chat_template = tokenizer.chat_template.replace(dynamic_date, f'"{PINNED_DATE}"')

    # Pre-render all (effort, seed, problem) requests on CPU before/while vLLM warms up.
    jobs: list[dict[str, Any]] = []
    skipped_overlong = 0
    for effort in efforts:
        for seed in seeds:
            for row in prompts:
                messages = [
                    {"role": "system", "content": row["system_prompt"]},
                    {"role": "user", "content": row["user_prompt"]},
                ]
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=effort,
                )
                if f"Reasoning: {effort}" not in rendered:
                    raise RuntimeError(f"Expected 'Reasoning: {effort}' in rendered Harmony prompt for {row['problem_id']}")
                ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
                if len(ids) > MAX_PROMPT:
                    skipped_overlong += 1
                    continue
                req_seed = int.from_bytes(
                    hashlib.sha256(f"{seed}|{effort}|{row['problem_id']}".encode()).digest()[:4],
                    "big",
                )
                jobs.append(
                    {
                        "problem_id": row["problem_id"],
                        "platform": row["platform"],
                        "difficulty": row["difficulty"],
                        "contest_date": row["contest_date"],
                        "effort": effort,
                        "experiment_seed": seed,
                        "request_seed": req_seed,
                        "prompt_tokens": len(ids),
                        "prompt_ids": ids,
                    }
                )

    vllm_cmd = [
        "vllm", "serve", str(snapshot),
        "--served-model-name", "gpt-oss-20b-base",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", str(MAX_CONTEXT),
        "--max-num-seqs", "256",
        "--max-num-batched-tokens", "16384",
        "--gpu-memory-utilization", "0.92",
        "--seed", "42",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
        "--return-tokens-as-token-ids",
    ]

    proc: subprocess.Popen | None = None
    records: list[dict[str, Any]] = []
    try:
        with log_path.open("wb") as log_fh:
            proc = subprocess.Popen(
                vllm_cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        _await_vllm_ready(proc, log_path, started)
        boot_s = round(time.monotonic() - started, 2)
        print(f"[ready] boot_s={boot_s} total_jobs={len(jobs)} skipped_overlong={skipped_overlong} gpu={_gpu_stats()}", flush=True)

        async def _run_all() -> list[dict[str, Any]]:
            sem = asyncio.Semaphore(concurrency)
            done_count = 0
            total_gen_tokens = 0
            gen_started = time.monotonic()
            last_report = gen_started
            out_records: list[dict[str, Any]] = []

            async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
                async def _one(job: dict[str, Any]) -> dict[str, Any]:
                    nonlocal done_count, total_gen_tokens, last_report
                    elapsed = time.monotonic() - started
                    if elapsed * HOURLY_USD / 3600.0 > BUDGET_CAP_USD:
                        raise RuntimeError(f"Budget cap ${BUDGET_CAP_USD} reached at {elapsed:.0f}s")
                    async with sem:
                        resp = await client.post(
                            "http://127.0.0.1:8000/v1/completions",
                            json={
                                "model": "gpt-oss-20b-base",
                                "prompt": job["prompt_ids"],
                                "return_token_ids": True,
                                "n": 1,
                                "seed": job["request_seed"],
                                "max_tokens": MAX_COMPLETION,
                                "temperature": temperature,
                                "top_p": top_p,
                            },
                        )
                        resp.raise_for_status()
                        choice = resp.json()["choices"][0]
                    token_ids = list(choice["token_ids"])
                    finish_reason = choice["finish_reason"]
                    parsed = _parse_harmony_channels(tokenizer, token_ids)
                    done_count += 1
                    total_gen_tokens += parsed["total_tokens"]
                    now = time.monotonic()
                    if now - last_report >= 20.0 or done_count == len(jobs):
                        last_report = now
                        dt = max(now - gen_started, 1e-3)
                        tps = total_gen_tokens / dt
                        est_usd = (now - started) * HOURLY_USD / 3600.0
                        status_obj = {
                            "run_id": run_id,
                            "done": done_count,
                            "total": len(jobs),
                            "total_gen_tokens": total_gen_tokens,
                            "tok_per_s": round(tps, 1),
                            "elapsed_s": round(now - started, 1),
                            "est_usd": round(est_usd, 3),
                            "gpu": _gpu_stats(),
                        }
                        progress_path.write_text(json.dumps(status_obj, indent=2) + "\n")
                        print(f"[progress] {json.dumps(status_obj)}", flush=True)
                    return {
                        "problem_id": job["problem_id"],
                        "platform": job["platform"],
                        "difficulty": job["difficulty"],
                        "contest_date": job["contest_date"],
                        "effort": job["effort"],
                        "experiment_seed": job["experiment_seed"],
                        "request_seed": job["request_seed"],
                        "prompt_tokens": job["prompt_tokens"],
                        "finish_reason": finish_reason,
                        "total_tokens": parsed["total_tokens"],
                        "reasoning_tokens": parsed["reasoning_tokens"],
                        "final_tokens": parsed["final_tokens"],
                        "valid_harmony": parsed["valid_harmony"],
                        "final_text": parsed["final_text"],
                        "reasoning_text": parsed["reasoning_text"],
                    }

                tasks = [asyncio.create_task(_one(j)) for j in jobs]
                for coro in asyncio.as_completed(tasks):
                    out_records.append(await coro)
            return out_records

        records = asyncio.run(_run_all())
        records.sort(key=lambda r: (r["effort"], r["experiment_seed"], r["problem_id"]))

        raw_path = out_dir / "raw_generations.jsonl"
        raw_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        elapsed_s = round(time.monotonic() - started, 2)
        est_usd = round(elapsed_s * HOURLY_USD / 3600.0, 4)
        meta = {
            "run_id": run_id,
            "model": MODEL,
            "revision": REVISION,
            "gpu": GPU,
            "efforts": efforts,
            "seeds": seeds,
            "temperature": temperature,
            "top_p": top_p,
            "max_completion_length": MAX_COMPLETION,
            "pinned_date": PINNED_DATE,
            "num_records": len(records),
            "skipped_overlong": skipped_overlong,
            "boot_s": boot_s,
            "elapsed_s": elapsed_s,
            "est_usd": est_usd,
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        results_vol.commit()
        print(f"[finished] {json.dumps(meta)}", flush=True)
        return {"meta": meta, "records": records}
    finally:
        _stop_proc(proc)


@app.local_entrypoint()
def main(
    run_id: str,
    prompts_file: str = str(HERE / "data/multilcb_val_100_prompts.jsonl"),
    out_dir: str = "",
    efforts: str = "low,high",
    seeds: str = "101,202",
    concurrency: int = 64,
    limit: int = 0,
) -> None:
    if os.environ.get("MODAL_PROFILE") != "anubrat23":
        raise ValueError("Set MODAL_PROFILE=anubrat23 before launching")
    prompt_path = Path(prompts_file)
    prompts = [json.loads(line) for line in prompt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        prompts = prompts[:limit]
    effort_list = [e.strip() for e in efforts.split(",") if e.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    target_dir = Path(out_dir) if out_dir else (HERE / "results" / run_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Dispatching {run_id}: {len(prompts)} prompts x {effort_list} x seeds {seed_list} "
        f"= {len(prompts) * len(effort_list) * len(seed_list)} gens on 1x {GPU}",
        flush=True,
    )
    res = run_eval_remote.remote(
        run_id=run_id,
        prompts=prompts,
        efforts=effort_list,
        seeds=seed_list,
        concurrency=concurrency,
    )
    meta = res["meta"]
    records = res["records"]
    (target_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (target_dir / "raw_generations.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    print(f"Saved {len(records)} raw generations to {target_dir / 'raw_generations.jsonl'} (est_usd=${meta['est_usd']})", flush=True)
