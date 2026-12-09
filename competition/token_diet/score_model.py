"""Score one GPT-OSS checkpoint and one seed with the recorded SmallMath protocol."""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError
from urllib.request import urlopen

import yaml
from dev_eval import DATA, generate, row_key, score_smallmath, write_json, write_rows
from huggingface_hub import snapshot_download
from smallmath_data import ROWS_SHA256, load_smallmath
from smallmath_report import metrics
from transformers import AutoTokenizer

REPO = DATA.parents[1]
BUDGET = 913


def model_reference(model, revision):
    if not Path(model).is_dir() and "@" in model:
        model, embedded = model.rsplit("@", 1)
        if revision and embedded != revision:
            raise ValueError("Conflicting checkpoint revisions in --model and --revision")
        revision = embedded
    if revision and not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("A model revision must be a 40-character Hub commit")
    return model, revision


def resolve_server_model(model, revision, base, base_revision, scratch):
    if model == base:
        if revision and revision != base_revision:
            raise ValueError(f"The measured base requires revision {base_revision}")
        return model, base_revision
    path = Path(model)
    if not path.is_dir():
        if not revision:
            raise ValueError("Supply --revision with the immutable commit of the checkpoint repository")
        path = Path(snapshot_download(model, revision=revision, token=False))
    if (path / "adapter_config.json").is_file():
        merged = scratch / "merged"
        subprocess.run([
            sys.executable, "-m", "competition.token_diet.export_checkpoint",
            "--adapter-dir", str(path.resolve()), "--output-dir", str(merged),
        ], cwd=REPO, check=True)
        return str(merged), None
    if not (path / "config.json").is_file():
        raise ValueError(f"{path} has neither a saved adapter nor a model config")
    return str(path.resolve()), None


def serve_environment():
    site = Path("/opt/serve/lib/python3.12/site-packages")
    libs = [site / "torch/lib", *sorted((site / "nvidia").glob("*/lib"))]
    inherited = [p for p in os.getenv("LD_LIBRARY_PATH", "").split(":") if p and "python" not in p]
    return dict(
        os.environ, PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat", LD_LIBRARY_PATH=":".join(map(str, [*libs, *inherited])),
        VLLM_NCCL_SO_PATH=str(site / "nvidia/nccl/lib/libnccl.so.2"), VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_SERVER_DEV_MODE="1", VLLM_ENFORCE_STRICT_TOOL_CALLING="0", OMP_NUM_THREADS="1",
    )


def score(args):
    model_id, revision = model_reference(args.model, args.revision)
    run = json.loads((DATA / "results/run-provenance.json").read_text())["smallmath"]
    command = list(run["server_command"])
    base = command[command.index("serve") + 1]
    base_revision = command[command.index("--revision") + 1]
    rows = load_smallmath(args.manifest)[:args.limit]
    out = args.output.resolve()
    if out == REPO or REPO in out.parents:
        raise ValueError("Choose a fresh --output directory outside the source checkout")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out}")

    recipe = yaml.safe_load((DATA / "grpo-full.yaml").read_text())
    if (recipe["model_name_or_path"], recipe["model_revision"]) != (base, base_revision):
        raise ValueError("Base model or revision differs between the measured run and recipe")
    tokenizer = AutoTokenizer.from_pretrained(base, revision=base_revision, token=False)
    # The pinned Harmony template inserts the wall-clock day into the system message.
    dynamic_date = 'strftime_now("%Y-%m-%d")'
    if tokenizer.chat_template.count(dynamic_date) != 1:
        raise ValueError("Pinned tokenizer no longer has the recorded dynamic date expression")
    tokenizer.chat_template = tokenizer.chat_template.replace(dynamic_date, '"2026-12-06"')
    recipe.setdefault("repetition_penalty", 1.0)
    client = SimpleNamespace(processing_class=tokenizer, args=SimpleNamespace(**recipe))

    with tempfile.TemporaryDirectory(dir=out, prefix="scratch-") as scratch:
        model, server_revision = resolve_server_model(model_id, revision, base, base_revision, Path(scratch))
        command[command.index("serve") + 1] = model
        if server_revision is None:
            start = command.index("--revision")
            del command[start:start + 2]
            command.extend(["--tokenizer", base])
        # An occupied port must never cause scoring requests to reach a different model.
        command.extend(["--served-model-name", "token-diet-" + Path(scratch).name])
        with (out / "server.log").open("w") as log:
            server = subprocess.Popen(command, cwd=scratch, env=serve_environment(), stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 1200
                while True:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"Server startup failed. See {out / 'server.log'}")
                    try:
                        with urlopen(recipe["vllm_server_base_url"] + "/v1/models", timeout=5) as response:
                            models = json.load(response)["data"]
                        if any(m["id"] == command[-1] for m in models):
                            break
                        raise RuntimeError("Evaluation port is already owned by another model server")
                    except URLError:
                        time.sleep(2)
                answers = asyncio.run(generate(client, rows, out, 0, "smallmath", experiment_seed=args.seed, score=score_smallmath))
            finally:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

    levels = {row_key(row): row["level"] for row in rows}
    for answer in answers:
        answer["level"] = levels[row_key(answer)]
    write_rows(out / "answers.jsonl", answers)
    report = {
        "model": model_id, "revision": revision or (base_revision if model_id == base else None),
        "seed": args.seed, "smoke": len(rows) != 600, "smallmath_sha256": ROWS_SHA256,
        "token_budget": BUDGET, **metrics(answers, BUDGET),
    }
    write_json(out / "score.json", report)
    print(json.dumps(report), flush=True)  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Base Hub ID, model/adapter directory, or checkpoint Hub ID@commit")
    parser.add_argument("--revision", help="Immutable Hub commit for a remote checkpoint")
    parser.add_argument("--seed", required=True, type=int, help="Experiment seed (reported runs: 101, 202, 303)")
    parser.add_argument("--output", type=Path, required=True, help="Fresh external directory for scores and logs")
    parser.add_argument("--manifest", type=Path, help="Optional local copy of the pinned public eval/manifest.jsonl")
    parser.add_argument("--limit", type=int, help="Smoke test using the first N questions, 1–599")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit < 600:
        parser.error("--limit is for smoke tests and must be between 1 and 599")
    score(args)
