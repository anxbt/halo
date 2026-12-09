"""Streaming Scala datagen: one GPU container for the whole run, grading overlapped with generation.

Replaces the stage barriers of run_scala_datagen.sh (generate ALL -> grade ALL -> next stage) with a per-problem
pipeline:

    initial x8 graded -> repair jobs (same rule as build_next_prompts.repair_jobs)
                      -> teacher ref (GLM-5.4, then DeepSeek) when 0/8 pass and the pool has no reference
    initial+repair graded, ref verified, still unsolved -> 3 bridge jobs
    bridge graded, still unsolved -> <=2 bridge-repair (brep1) jobs

GPU: modal_gen_scala.serve_queue (vLLM, 1 RTX-PRO-6000) fed through a modal.Queue. Jobs wait in a local priority
heap (brep > bridge > repair > initial) and only ~GPU_BUFFER of them sit in the Modal queue, so follow-ups jump ahead.
Grading: modal_grade_scala.grade_scala_remote on up to MAX_CONTAINERS CPU containers, micro-batches of CHUNK rows.

Writes the same files as run_scala_datagen.sh (jobs_*, gen_*, graded_*, teacher_*), appended and flushed per row, so
curate_datasets.py, build_problem_ledger.py and datagen_status.py work unchanged. Restart with the same --run-dir
to resume: graded rows are reused, generated-but-ungraded rows are graded, everything else is re-queued.

Run (see run_scala_datagen.sh --stream):
  uv run --no-project --no-config --with modal python3 stream_scala_datagen.py \
      --pool-jsonl problems_pool.jsonl --tests-jsonl tests_compacted.jsonl --run-dir runs/<tag> --exclude-dryrun
"""

from __future__ import annotations

import argparse
import asyncio
import heapq
import itertools
import json
import queue
import time
from pathlib import Path
from typing import Any

import modal

import modal_gen_scala as gen_mod
import modal_grade_scala as grade_mod
from baseten_teacher_ref import _call_one as teacher_call
from build_next_prompts import bridge_jobs, initial_jobs, repair_jobs

# stage -> (jobs/gen/graded file suffix, heap priority: lower runs first)
STAGES = {
    "initial": ("initial", 3),
    "repair": ("repair_high", 2),
    "bridge": ("bridge", 1),
    "brep": ("bridge_repair", 0),
}
TEACHERS = [  # (file tag, model, max_tokens, reasoning_effort), tried in order until one verifies
    ("glm", "zai-org/GLM-5.4", 131072, "high"),
    ("ds", "deepseek-ai/DeepSeek-V4-Pro-0813", 65536, None),
]
GPU_BUFFER = 192  # jobs handed to Modal at once: 128 vLLM slots + a short queue
GRADE_FLUSH_S = 10.0
MAX_GPU_SPAWNS = 10  # idle exit is short (180 s), so the tail can re-boot a few times; budget still caps spend


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.run = args.run_dir
        self.run.mkdir(parents=True, exist_ok=True)
        self.run_id = self.run.name
        pool = _read(args.pool_jsonl)
        if args.only_dryrun:
            pool = [r for r in pool if r.get("is_dryrun_50")]
        if args.exclude_dryrun:
            pool = [r for r in pool if not r.get("is_dryrun_50")]
        if args.limit:
            pool = pool[: args.limit]
        self.pool = {r["problem_id"]: r for r in pool}
        self.tests: dict[str, list[dict[str, str]]] = {}
        with args.tests_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["problem_id"] in self.pool:
                    self.tests[r["problem_id"]] = r["tests"]

        # resume state from disk
        self.graded: dict[str, dict[str, Any]] = {}
        self.gen: dict[str, dict[str, Any]] = {}
        self.jobs_seen: set[str] = set()
        for suffix, _ in STAGES.values():
            self.graded.update({r["attempt_id"]: r for r in _read(self.run / f"graded_{suffix}.jsonl")})
            self.gen.update({r["attempt_id"]: r for r in _read(self.run / f"gen_{suffix}.jsonl")})
            self.jobs_seen.update(r["attempt_id"] for r in _read(self.run / f"jobs_{suffix}.jsonl"))
        self.teacher_rows = {
            f"{tag}_{kind}": {r["problem_id"]: r for r in _read(self.run / f"teacher_{tag}_{kind}.jsonl")}
            for tag, *_ in TEACHERS
            for kind in ("raw", "verified")
        }
        self.fh = {
            f"{kind}_{suffix}": (self.run / f"{kind}_{suffix}.jsonl").open("a", encoding="utf-8")
            for suffix, _ in STAGES.values()
            for kind in ("jobs", "gen", "graded")
        }
        for key in self.teacher_rows:
            self.fh[f"teacher_{key}"] = (self.run / f"teacher_{key}.jsonl").open("a", encoding="utf-8")

        # live state
        self.stage_of: dict[str, str] = {}  # attempt_id -> stage
        self.pid_of: dict[str, str] = {}  # attempt_id -> problem_id
        self.pending: dict[tuple[str, str], set[str]] = {}  # (pid, stage) -> attempt_ids not yet terminal
        self.rows: dict[tuple[str, str], list[dict[str, Any]]] = {}  # (pid, stage) -> graded rows
        self.repair_done: set[str] = set()
        self.teacher: dict[str, dict[str, Any] | None] = {}  # pid -> verified ref (None = none found)
        self.teacher_running: set[str] = set()
        self.terminal: set[str] = set()
        self.heap: list[tuple[int, int, dict[str, Any]]] = []
        self.seq = itertools.count()
        self.at_gpu: dict[str, dict[str, Any]] = {}  # handed to Modal, result not back yet
        self.grade_buf: list[dict[str, Any]] = []
        self.grade_buf_t = 0.0
        self.tasks: set[asyncio.Task] = set()
        self.teacher_workers = args.teacher_workers
        self.counts = {s: {"queued": 0, "gen": 0, "graded": 0, "gen_error": 0} for s in STAGES}
        self.gpu_usd = 0.0
        self.fatal: BaseException | None = None
        self.started = time.monotonic()

    # ---------- bookkeeping ----------
    def _write(self, key: str, row: dict[str, Any]) -> None:
        self.fh[key].write(json.dumps(row) + "\n")
        self.fh[key].flush()

    def _spawn(self, coro: Any) -> None:
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self._task_done)

    def _task_done(self, t: asyncio.Task) -> None:
        self.tasks.discard(t)
        if not t.cancelled() and t.exception() is not None:
            self.fatal = t.exception()

    def submit(self, stage: str, jobs: list[dict[str, Any]]) -> None:
        """Queue one problem's jobs for a stage (jobs must be non-empty)."""
        pid = jobs[0]["problem_id"]
        suffix, prio = STAGES[stage]
        self.pending[(pid, stage)] = {j["attempt_id"] for j in jobs}
        self.rows.setdefault((pid, stage), [])
        loop = asyncio.get_running_loop()
        for j in jobs:
            aid = j["attempt_id"]
            self.stage_of[aid] = stage
            self.pid_of[aid] = pid
            self.counts[stage]["queued"] += 1
            if aid not in self.jobs_seen:
                self._write(f"jobs_{suffix}", j)
                self.jobs_seen.add(aid)
            if aid in self.graded:  # resume: already graded
                loop.call_soon(self.on_graded, self.graded[aid])
            elif aid in self.gen:  # resume: generated, not graded
                self.add_to_grade(self.gen[aid])
            else:
                heapq.heappush(self.heap, (prio, next(self.seq), j))

    # ---------- results ----------
    def on_gen(self, rec: dict[str, Any]) -> None:
        aid = rec["attempt_id"]
        self.at_gpu.pop(aid, None)
        stage = self.stage_of.get(aid)
        if stage is None:
            return
        if "gen_error" in rec:
            self.counts[stage]["gen_error"] += 1
            print(f"[gen_error] {aid}: {rec['gen_error']}", flush=True)
            self._terminal_attempt(self.pid_of[aid], stage, aid)
            return
        if aid in self.gen:  # duplicate delivery (container resume re-sends partial records)
            return
        self.gen[aid] = rec
        self._write(f"gen_{STAGES[stage][0]}", rec)
        self.counts[stage]["gen"] += 1
        self.add_to_grade(rec)

    def add_to_grade(self, rec: dict[str, Any]) -> None:
        if not self.grade_buf:
            self.grade_buf_t = time.monotonic()
        self.grade_buf.append(dict(rec))
        if len(self.grade_buf) >= grade_mod.CHUNK:
            self.flush_grades()

    def flush_grades(self) -> None:
        if self.grade_buf:
            batch, self.grade_buf = self.grade_buf, []
            self._spawn(self.grade(batch))

    async def grade(self, gens: list[dict[str, Any]]) -> None:
        to_grade, pre = grade_mod.prepare_gens(gens, self.pool)
        raw: dict[str, dict[str, Any]] = {}
        if to_grade:
            tests = {s["problem_id"]: self.tests.get(s["problem_id"], []) for s in to_grade}
            for attempt in range(3):
                try:
                    for r in await grade_mod.grade_scala_remote.remote.aio(to_grade, tests):
                        raw[r["attempt_id"]] = r
                    break
                except Exception as exc:  # container preempted / transient: retry the chunk
                    if attempt == 2:
                        raise
                    print(f"[grade] retry after {type(exc).__name__}: {exc}", flush=True)
                    await asyncio.sleep(10)
        for g in gens:
            row = grade_mod.merge_graded(g, raw.get(g["attempt_id"]), pre.get(g["attempt_id"]))
            self.graded[row["attempt_id"]] = row
            self._write(f"graded_{STAGES[self.stage_of[row['attempt_id']]][0]}", row)
            self.on_graded(row)

    def on_graded(self, row: dict[str, Any]) -> None:
        stage = self.stage_of[row["attempt_id"]]
        self.counts[stage]["graded"] += 1
        self.rows[(row["problem_id"], stage)].append(row)
        self._terminal_attempt(row["problem_id"], stage, row["attempt_id"])

    def _terminal_attempt(self, pid: str, stage: str, aid: str) -> None:
        left = self.pending.get((pid, stage))
        if left is None or aid not in left:
            return
        left.discard(aid)
        if not left:
            getattr(self, f"after_{stage}")(pid)

    # ---------- per-problem state machine ----------
    def _solved(self, pid: str, stages: tuple[str, ...]) -> bool:
        return any(r.get("all_passed") for s in stages for r in self.rows.get((pid, s), []))

    def after_initial(self, pid: str) -> None:
        row = self.pool[pid]
        if not self._solved(pid, ("initial",)) and not row.get("reference_solution"):
            self.teacher_running.add(pid)
            self._spawn(self.fetch_teacher(pid))  # starts at 0/8, in parallel with repair
        jobs = repair_jobs(row, self.rows[(pid, "initial")], id_tag="rep1")
        if jobs:
            self.submit("repair", jobs)
        else:
            self.after_repair(pid)

    def after_repair(self, pid: str) -> None:
        self.repair_done.add(pid)
        self.maybe_bridge(pid)

    def maybe_bridge(self, pid: str) -> None:
        if pid not in self.repair_done or pid in self.teacher_running or pid in self.terminal:
            return
        if (pid, "bridge") in self.pending:
            return
        if self._solved(pid, ("initial", "repair")):
            return self.finish(pid)
        jobs = bridge_jobs(self.pool[pid], self.teacher.get(pid))
        if jobs:
            self.submit("bridge", jobs)
        else:
            self.finish(pid)

    def after_bridge(self, pid: str) -> None:
        if self._solved(pid, ("initial", "repair", "bridge")):
            return self.finish(pid)
        jobs = repair_jobs(self.pool[pid], self.rows[(pid, "bridge")], id_tag="brep1")
        if jobs:
            self.submit("brep", jobs)
        else:
            self.finish(pid)

    def after_brep(self, pid: str) -> None:
        self.finish(pid)

    def finish(self, pid: str) -> None:
        self.terminal.add(pid)

    async def fetch_teacher(self, pid: str) -> None:
        """Teacher ladder for one problem: reuse files on resume, else call + verify on Modal CPU."""
        try:
            for tag, model, max_tokens, effort in TEACHERS:
                ver = self.teacher_rows[f"{tag}_verified"].get(pid)
                if ver is None:
                    raw = self.teacher_rows[f"{tag}_raw"].get(pid)
                    if raw is None:
                        async with self.teacher_sem:
                            raw = await asyncio.to_thread(
                                teacher_call, self.pool[pid], model, "python", max_tokens, 3600, effort
                            )
                        self.teacher_rows[f"{tag}_raw"][pid] = raw
                        self._write(f"teacher_{tag}_raw", raw)
                    if not raw.get("code"):
                        continue
                    tol = grade_mod._sandbox_helpers().detect_float_tolerance(self.pool[pid]["user_prompt"])
                    out = await grade_mod.grade_refs_remote.remote.aio(
                        [{**raw, "tolerance": tol}], {pid: self.tests.get(pid, [])}
                    )
                    ver = out[0]
                    self.teacher_rows[f"{tag}_verified"][pid] = ver
                    self._write(f"teacher_{tag}_verified", ver)
                if ver.get("verified_pass") and ver.get("code"):
                    self.teacher[pid] = ver
                    return
            self.teacher[pid] = None
        finally:
            self.teacher_running.discard(pid)
            self.maybe_bridge(pid)

    # ---------- GPU feeding ----------
    async def feed(self, jobs_q: modal.Queue) -> None:
        batch = []
        while self.heap and len(self.at_gpu) < GPU_BUFFER:
            _, _, j = heapq.heappop(self.heap)
            self.at_gpu[j["attempt_id"]] = j
            batch.append(j)
        if batch:
            await jobs_q.put_many.aio(batch)

    def requeue_lost(self) -> None:
        """Before a (re)spawn: jobs the old container held go back to the front of their priority band."""
        for aid, j in self.at_gpu.items():
            heapq.heappush(self.heap, (STAGES[self.stage_of[aid]][1], -next(self.seq), j))
        self.at_gpu.clear()

    def done(self) -> bool:
        return len(self.terminal) == len(self.pool) and not self.tasks and not self.grade_buf

    def progress(self) -> str:
        c = " ".join(f"{s}={v['graded']}/{v['gen']}/{v['queued']}" for s, v in self.counts.items())
        solved = sum(1 for pid in self.pool if self._solved(pid, tuple(STAGES)))
        return (
            f"[stream] t={time.monotonic() - self.started:.0f}s graded/gen/queued {c} | heap={len(self.heap)} "
            f"at_gpu={len(self.at_gpu)} tasks={len(self.tasks)} teacher={len(self.teacher_running)} | "
            f"problems done {len(self.terminal)}/{len(self.pool)} solved {solved} | gpu_usd>={self.gpu_usd:.2f}"
        )

    async def main(self, jobs_q: modal.Queue, results_q: modal.Queue, budget_usd: float) -> None:
        self.teacher_sem = asyncio.Semaphore(self.teacher_workers)
        for row in self.pool.values():  # grouped per problem: early problems finish early
            self.submit("initial", initial_jobs(row))
        spawns = 0
        call = None
        last_log = 0.0
        while not self.done():
            if self.fatal:
                raise self.fatal
            if self.heap or self.at_gpu:
                if call is None:
                    if spawns >= MAX_GPU_SPAWNS or self.gpu_usd >= budget_usd:
                        raise RuntimeError(f"GPU spawn limit/budget hit (spawns={spawns}, ${self.gpu_usd:.2f})")
                    self.requeue_lost()
                    call = await gen_mod.serve_queue.spawn.aio(
                        self.run_id, jobs_q, results_q, budget_usd=budget_usd - self.gpu_usd
                    )
                    spawns += 1
                    print(f"[stream] GPU container spawned ({spawns}/{MAX_GPU_SPAWNS})", flush=True)
                await self.feed(jobs_q)
            try:
                recs = await results_q.get_many.aio(256, block=True, timeout=1.0)
            except queue.Empty:
                recs = []
            for rec in recs:
                self.on_gen(rec)
            if self.grade_buf and time.monotonic() - self.grade_buf_t >= GRADE_FLUSH_S:
                self.flush_grades()
            if call is not None:
                try:
                    summary = await call.get.aio(timeout=0)
                    self.gpu_usd += float(summary.get("est_usd", 0.0))
                    print(f"[stream] GPU container exited: {summary}", flush=True)
                    call = None
                except TimeoutError:
                    pass
                except Exception as exc:
                    print(f"[stream] GPU container failed: {type(exc).__name__}: {exc}", flush=True)
                    self.gpu_usd += 0.5  # runtime unknown; count something so a crash loop hits the budget
                    await call.cancel.aio()  # a half-alive container must not keep pulling from jobs_q
                    call = None
            if time.monotonic() - last_log >= 60:
                print(self.progress(), flush=True)
                last_log = time.monotonic()
        if call is not None:
            await jobs_q.put.aio(None)
            summary = await call.get.aio(timeout=600)
            self.gpu_usd += float(summary.get("est_usd", 0.0))
            print(f"[stream] GPU container exited: {summary}", flush=True)
        print(self.progress(), flush=True)
        self.write_teacher_merge()
        print(json.dumps({"run_dir": str(self.run), "gpu_usd": round(self.gpu_usd, 3), "counts": self.counts}), flush=True)

    def write_teacher_merge(self) -> None:
        by_pid: dict[str, dict[str, Any]] = {}
        for tag, *_ in TEACHERS:
            for r in _read(self.run / f"teacher_{tag}_verified.jsonl"):
                if r.get("verified_pass") and r.get("code") and r["problem_id"] not in by_pid:
                    by_pid[r["problem_id"]] = r
        (self.run / "teacher_all_verified.jsonl").write_text(
            "".join(json.dumps(by_pid[k]) + "\n" for k in sorted(by_pid)), encoding="utf-8"
        )
        print(f"[teacher-merge] verified teacher refs: {len(by_pid)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--tests-jsonl", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--only-dryrun", action="store_true")
    p.add_argument("--exclude-dryrun", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="first N problems only (smoke tests)")
    p.add_argument("--teacher-workers", type=int, default=16)
    p.add_argument("--budget-usd", type=float, default=gen_mod.STREAM_BUDGET_USD, help="GPU budget for the whole run")
    args = p.parse_args()

    pipe = Pipeline(args)
    print(f"[stream] problems={len(pipe.pool)} resume: gen={len(pipe.gen)} graded={len(pipe.graded)}", flush=True)
    with modal.enable_output(), gen_mod.app.run(), grade_mod.app.run():
        with modal.Queue.ephemeral() as jobs_q, modal.Queue.ephemeral() as results_q:
            asyncio.run(pipe.main(jobs_q, results_q, args.budget_usd))


if __name__ == "__main__":
    main()
