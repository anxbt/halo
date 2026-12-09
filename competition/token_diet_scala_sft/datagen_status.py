"""One-line, read-only health check for a run_scala_datagen.sh run; appends it to status_history.jsonl.

Run: uv run --no-project --no-config --with "daytona[v0-sdk]" python3 datagen_status.py <run_dir>
Handles both the staged path and --stream (stream_scala_datagen.py); GPU and CPU grading are Modal apps.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from daytona_grade_scala import PROJECT_LABEL, _load_daytona_client

IST = ZoneInfo("Asia/Kolkata")
# (stage, jobs, gen, graded) in run_scala_datagen.sh order; teacher refs run between repair_low and bridge_low.
GPU_STAGES = [
    ("initial", "jobs_initial", "gen_initial", "graded_initial"),
    ("repair_low", "jobs_repair_high", "gen_repair_high", "graded_repair_high"),
    ("bridge_low", "jobs_bridge", "gen_bridge", "graded_bridge"),
    ("bridge_repair_low", "jobs_bridge_repair", "gen_bridge_repair", "graded_bridge_repair"),
]
ERROR_RE = re.compile(r"Traceback|:error\]")
USD_RE = re.compile(r"stage_est_usd=\$([0-9.]+)")
STREAM_GPU_RE = re.compile(r"gpu_usd>=([0-9.]+)")
STREAM_GEN_RE = re.compile(r"\[gen\] done=.*est_usd=([0-9.]+)")


def _lines(path: Path) -> int:
    if not path.exists():
        return -1
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def _current_step(run: Path) -> tuple[str, int, int]:
    """(step label, done rows, wanted rows) for the first unfinished stage."""
    for i, (stage, jobs, gen, graded) in enumerate(GPU_STAGES):
        n_jobs, n_gen, n_graded = (_lines(run / f"{f}.jsonl") for f in (jobs, gen, graded))
        if n_jobs < 0:
            return ("teacher" if i == 2 else f"{stage}:prep"), 0, 0
        if n_gen < n_jobs:
            return f"{stage}:gen", max(n_gen, 0), n_jobs
        if n_graded < n_gen:
            return f"{stage}:grade", max(n_graded, 0), n_gen
    return "curate", 0, 0


def _solved(run: Path) -> tuple[int, int]:
    solved, seen = set(), set()
    for gp in run.glob("graded_*.jsonl"):
        for line in gp.open(encoding="utf-8"):
            r = json.loads(line)
            seen.add(r["problem_id"])
            if r.get("all_passed"):
                solved.add(r["problem_id"])
    return len(solved), len(seen)


def _stream_step(run: Path) -> tuple[str, int, int]:
    """Streaming run: all stages advance at once, so progress = graded rows / queued jobs over every stage."""
    done = sum(max(_lines(run / f"{g}.jsonl"), 0) for _, _, _, g in GPU_STAGES)
    want = sum(max(_lines(run / f"{j}.jsonl"), 0) for _, j, _, _ in GPU_STAGES)
    return "stream", done, want


def _spend(run: Path, log_text: str) -> float:
    """GPU: staged = sum of each stage's peak stage_est_usd; stream = exited containers (gpu_usd>=) + live one.
    Teacher: est_cost_usd in teacher raw files."""
    gpu, peak = 0.0, 0.0
    if "[stream]" in log_text:
        exited = STREAM_GPU_RE.findall(log_text)
        gpu = float(exited[-1]) if exited else 0.0
        live_part = log_text.rsplit("GPU container exited", 1)[-1] if "GPU container exited" in log_text else log_text
        live = STREAM_GEN_RE.findall(live_part)
        peak = float(live[-1]) if live else 0.0
    else:
        for v in map(float, USD_RE.findall(log_text)):
            if v < peak:
                gpu += peak
            peak = v
    teacher = sum(json.loads(l).get("est_cost_usd") or 0.0
                  for tp in run.glob("teacher_*_raw.jsonl") for l in tp.open(encoding="utf-8") if l.strip())
    return gpu + peak + teacher


def _cloud() -> tuple[str, str]:
    """(gpu, sandboxes): gpu=ACTIVE when a token-diet-scala-datagen app has a live container; sandboxes = Daytona."""
    try:
        out = subprocess.run(["uvx", "--from", "modal", "modal", "app", "list", "--json"],
                             capture_output=True, text=True, timeout=120, check=True).stdout
        apps = [a for a in json.loads(out) if a.get("description") == "token-diet-scala-datagen" and a.get("state") != "stopped"]
        gpu = "ACTIVE" if any(int(a.get("tasks") or 0) > 0 for a in apps) else "off"
    except Exception:
        gpu = "?"
    try:
        res = _load_daytona_client().list()
        sbx = str(sum(1 for sb in (getattr(res, "items", res) or [])
                      if (getattr(sb, "labels", None) or {}).get("project") == PROJECT_LABEL))
    except Exception:
        sbx = "?"
    return gpu, sbx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--budget-usd", type=float, default=30.0)
    p.add_argument("--stall-min", type=float, default=20.0)
    p.add_argument("--no-cloud", action="store_true")
    args = p.parse_args()
    run, now = args.run_dir, time.time()

    log = run / "run.log"
    log_text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    log_age_min = (now - log.stat().st_mtime) / 60 if log.exists() else float("inf")
    step, done, want = _stream_step(run) if "[stream]" in log_text else _current_step(run)
    if "[done]" in log_text:
        step = "done"
    rows_total = sum(max(_lines(gp), 0) for gp in run.glob("*.jsonl") if gp.name.startswith(("gen_", "graded_", "teacher_")))
    solved, seen = _solved(run)
    spend = _spend(run, log_text)
    gpu, sbx = ("skip", "skip") if args.no_cloud else _cloud()

    hist_path = run / "status_history.jsonl"
    prev = json.loads(hist_path.read_text().splitlines()[-1]) if hist_path.exists() and hist_path.stat().st_size else None
    rate = eta = None
    if prev:
        minutes = (now - prev["ts"]) / 60
        rate = (rows_total - prev["rows_total"]) / minutes if minutes > 0 else 0.0
        if rate and rate > 0 and want > done:
            eta = (datetime.now(IST) + timedelta(minutes=(want - done) / rate)).strftime("%H:%M IST")

    tail = "\n".join(log_text.splitlines()[-50:])
    in_gen_or_idle = step.endswith((":gen", ":prep")) or step in ("curate", "done", "stream")  # stream grades on Modal
    gpu_should_be_off = step in ("teacher", "curate", "done")
    if ERROR_RE.search(tail):
        verdict = "ERROR"
    elif spend > args.budget_usd:
        verdict = "OVER_BUDGET"
    elif (gpu == "ACTIVE" and gpu_should_be_off) or (sbx not in ("0", "?", "skip") and in_gen_or_idle):
        verdict = "LEAK"
    elif step != "done" and prev and rows_total == prev["rows_total"] and log_age_min >= args.stall_min:
        verdict = "STALL"
    elif step == "done":
        verdict = "DONE"
    else:
        verdict = "OK"

    rate_txt = f"{rate:.0f} rows/min" if rate is not None else "n/a"
    line = (f"stage={step} {done}/{want} | solved {solved}/{seen} | rate {rate_txt} | stage_ETA {eta or 'n/a'} | "
            f"spend >=${spend:.2f} | gpu={gpu} sbx={sbx} | log_age {log_age_min:.0f}m | {verdict}")
    print(line)
    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": now, "rows_total": rows_total, "step": step, "solved": solved,
                             "spend": round(spend, 3), "verdict": verdict, "line": line}) + "\n")


if __name__ == "__main__":
    main()
