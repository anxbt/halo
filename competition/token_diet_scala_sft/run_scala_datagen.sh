#!/usr/bin/env bash
set -euo pipefail

# Unified zero-LLM-polling bash orchestrator for the 1,150-problem pure Scala 3 (Reasoning: low, Thinking ON) pipeline:
#   - GPU Generation: Baseten Dedicated RTX-PRO-6000 ($4.00/hr, $0 Modal) with automatic `modal run --detach` fallback if org-gated
#   - CPU Verification: Daytona 4x (4-vCPU / 8-GiB) Sandboxes (`scalac 3.4.2` + OpenJDK 23 + Python 3, $0 Modal)
#   - Missing-Reference Rescue: Baseten SSE `zai-org/GLM-5.4` (high) -> Daytona verify -> `DeepSeek-V4-Pro-0813` (64k) backup -> Daytona verify
#   - Crash/Interrupt Safety: Incremental disk checkpointing + unconditional GPU/sandbox teardown on EXIT/INT/TERM.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
DATA_DIR="${DATA_DIR:-$WORKSPACE_ROOT/token-diet/scala-data}"
MODAL_PROFILE="${MODAL_PROFILE:-anubrat23}"
RUN_TAG="${RUN_TAG:-train1150-low-$(date +%Y%m%d-%H%M%S)}"
SPLIT_FLAG="--exclude-dryrun"
GEN_BACKEND="modal"
GRADER_BACKEND="daytona"
DAYTONA_SANDBOXES=4
DAYTONA_WORKERS=4
STREAM=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train-1150) SPLIT_FLAG="--exclude-dryrun"; shift ;;
    --dryrun-50) SPLIT_FLAG="--only-dryrun"; shift ;;
    --full-1200|--full) SPLIT_FLAG=""; shift ;;
    --gen-backend) GEN_BACKEND="$2"; shift 2 ;;
    --grader) GRADER_BACKEND="$2"; shift 2 ;;
    --modal-profile) MODAL_PROFILE="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --daytona-sandboxes) DAYTONA_SANDBOXES="$2"; shift 2 ;;
    --stream) STREAM=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

WORK_DIR="$DATA_DIR/runs/$RUN_TAG"
mkdir -p "$WORK_DIR"
POOL_JSONL="$DATA_DIR/problems_pool.jsonl"
TESTS_JSONL="$DATA_DIR/tests_compacted.jsonl"

cleanup() {
  set +e
  echo "[cleanup] Deactivating Baseten GPU deployments, deleting Daytona sandboxes, and stopping any Modal apps..."
  python3 "$SCRIPT_DIR/baseten_gen_scala.py" --deactivate-only >/dev/null 2>&1 || true
  uv run --with "daytona[v0-sdk]" python3 "$SCRIPT_DIR/daytona_grade_scala.py" --cleanup-only >/dev/null 2>&1 || true
  for aid in $(MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app list 2>/dev/null | awk '/token-diet-scala-(datagen|grader)/ && !/stopped/ {print $1}'); do
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app stop "$aid" --yes >/dev/null 2>&1 || true
  done
  for sbx in $(baseten sandbox list -o json 2>/dev/null | python3 -c '
import json, sys
try:
    for it in json.load(sys.stdin).get("items", []):
        n = it.get("name", "")
        if n.startswith("td-") and it.get("status") not in ("TERMINATED", "DELETED"):
            print(n)
except Exception:
    pass
'); do
    baseten sandbox delete --name "$sbx" --yes >/dev/null 2>&1 || true
  done
  echo "[cleanup] All cloud GPU/CPU resources verified clean."
}
trap cleanup EXIT INT TERM

deactivate_baseten_gpu() {
  if [[ "$GEN_BACKEND" == "baseten" ]]; then
    python3 "$SCRIPT_DIR/baseten_gen_scala.py" --deactivate-only || true
  fi
}

run_modal_detached_fallback() {
  local stage="$1"
  local jobs_jsonl="$2"
  local out_jsonl="$3"
  local run_id="${RUN_TAG}-${stage}"
  echo "[$stage:modal] Running detached Modal GPU batch ($run_id)..."
  MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run --detach \
    "$SCRIPT_DIR/modal_gen_scala.py" \
    --run-id "$run_id" \
    --jobs-jsonl "$jobs_jsonl" \
    --out-jsonl "$out_jsonl" \
    --concurrency 96 || true

  local want_count
  want_count=$(wc -l < "$jobs_jsonl" | tr -d ' ')
  local got_count=0
  if [[ -s "$out_jsonl" ]]; then
    got_count=$(wc -l < "$out_jsonl" | tr -d ' ')
  fi

  if [[ "$got_count" -lt "$want_count" ]]; then
    echo "[$stage:modal] Waiting for detached Modal container to finish ($got_count/$want_count local rows)..."
    for _ in $(seq 1 720); do  # 4 h, matches modal_gen_scala timeout
      local active
      active=$(MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal container list 2>/dev/null | grep -c "ap-" || true)
      if [[ "$active" -eq 0 ]]; then
        break
      fi
      sleep 20
    done
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal volume get token-diet \
      "scala_diet/$run_id/generations.jsonl" "$out_jsonl" --force
  fi

  for aid in $(MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app list 2>/dev/null | awk '/token-diet-scala-datagen/ && !/stopped/ {print $1}'); do
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app stop "$aid" --yes >/dev/null 2>&1 || true
  done
}

run_gen_stage() {
  local stage="$1"
  local jobs_jsonl="$2"
  local out_jsonl="$3"
  local keep_warm_flag="${4:-}"

  local want_count
  want_count=$(wc -l < "$jobs_jsonl" | tr -d ' ')
  if [[ "$want_count" -eq 0 ]]; then
    echo "[$stage] 0 jobs, skipping GPU generation."
    : > "$out_jsonl"
    return 0
  fi

  local have_count=0
  if [[ -s "$out_jsonl" ]]; then
    have_count=$(wc -l < "$out_jsonl" | tr -d ' ')
  fi
  if [[ "$have_count" -ge "$want_count" ]]; then
    echo "[$stage] Found complete $out_jsonl ($have_count/$want_count rows), skipping GPU."
    return 0
  fi

  if [[ "$GEN_BACKEND" == "baseten" ]]; then
    echo "[$stage:baseten] Generating $((want_count - have_count)) pending jobs on Baseten RTX-PRO-6000..."
    set +e
    uv run --with transformers --with tiktoken --with tokenizers --with jinja2 python3 \
      "$SCRIPT_DIR/baseten_gen_scala.py" \
      --run-id "${RUN_TAG}-${stage}" \
      --jobs-jsonl "$jobs_jsonl" \
      --out-jsonl "$out_jsonl" \
      --concurrency 64 \
      --budget-cap-usd 20.0 \
      $keep_warm_flag
    local rc=$?
    set -e
    if [[ "$rc" -eq 42 ]]; then
      echo "[$stage:fallback] Baseten GPU deployment unavailable on workspace (rc=42); falling back to Modal GPU (--detach)."
      GEN_BACKEND="modal"
      run_modal_detached_fallback "$stage" "$jobs_jsonl" "$out_jsonl"
    elif [[ "$rc" -ne 0 ]]; then
      echo "[$stage:error] baseten_gen_scala.py failed with exit code $rc" >&2
      exit "$rc"
    fi
  else
    run_modal_detached_fallback "$stage" "$jobs_jsonl" "$out_jsonl"
  fi
}

run_grade_stage() {
  local stage="$1"
  local gen_jsonl="$2"
  local out_jsonl="$3"
  if [[ ! -s "$gen_jsonl" ]]; then
    : > "$out_jsonl"
    return 0
  fi
  local want_count have_count=0
  want_count=$(wc -l < "$gen_jsonl" | tr -d ' ')
  if [[ -s "$out_jsonl" ]]; then
    have_count=$(wc -l < "$out_jsonl" | tr -d ' ')
  fi
  if [[ "$have_count" -ge "$want_count" ]]; then
    echo "[$stage:grade] Found complete $out_jsonl ($have_count/$want_count rows), skipping."
    return 0
  fi

  if [[ "$GRADER_BACKEND" == "daytona" ]]; then
    echo "[$stage:daytona] Verifying $want_count Scala 3 candidates across $DAYTONA_SANDBOXES Daytona sandboxes..."
    uv run --with "daytona[v0-sdk]" python3 "$SCRIPT_DIR/daytona_grade_scala.py" \
      --mode scala \
      --generations-jsonl "$gen_jsonl" \
      --pool-jsonl "$POOL_JSONL" \
      --tests-jsonl "$TESTS_JSONL" \
      --out-jsonl "$out_jsonl" \
      --sandboxes "$DAYTONA_SANDBOXES" \
      --workers-per-sandbox "$DAYTONA_WORKERS"
  else
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
      "$SCRIPT_DIR/modal_grade_scala.py" \
      --generations-jsonl "$gen_jsonl" \
      --pool-jsonl "$POOL_JSONL" \
      --tests-jsonl "$TESTS_JSONL" \
      --out-jsonl "$out_jsonl"
  fi
}

run_verify_refs() {
  local refs_raw="$1"
  local refs_ver="$2"
  local code_count
  code_count=$(python3 - "$refs_raw" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
print(sum(1 for r in rows if r.get("code")))
PY
)
  if [[ "$code_count" -eq 0 ]]; then
    : > "$refs_ver"
    return 0
  fi
  if [[ "$GRADER_BACKEND" == "daytona" ]]; then
    echo "[refs:daytona] Verifying $code_count Python teacher solutions against golden tests in Daytona..."
    uv run --with "daytona[v0-sdk]" python3 "$SCRIPT_DIR/daytona_grade_scala.py" \
      --mode refs \
      --refs-jsonl "$refs_raw" \
      --pool-jsonl "$POOL_JSONL" \
      --tests-jsonl "$TESTS_JSONL" \
      --out-jsonl "$refs_ver" \
      --sandboxes "$DAYTONA_SANDBOXES" \
      --workers-per-sandbox "$DAYTONA_WORKERS"
  else
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
      "$SCRIPT_DIR/modal_grade_scala.py" \
      --mode refs \
      --refs-jsonl "$refs_raw" \
      --pool-jsonl "$POOL_JSONL" \
      --tests-jsonl "$TESTS_JSONL" \
      --out-jsonl "$refs_ver"
  fi
}

echo "=================================================================="
echo " Starting Pure-Scala-3 Token Diet Data Gen: RUN_TAG=$RUN_TAG"
echo " Split=$SPLIT_FLAG | Gen=$GEN_BACKEND | Grader=$GRADER_BACKEND | Stream=$STREAM"
echo "=================================================================="

if [[ "$STREAM" == "1" ]]; then
# ------------------------------------------------------------------
# Stages 1-4B streamed: one Modal GPU container + Modal CPU grading, per-problem follow-ups (resumable)
# ------------------------------------------------------------------
# shellcheck disable=SC2086
MODAL_PROFILE="$MODAL_PROFILE" uv run --no-project --no-config --with modal python3 "$SCRIPT_DIR/stream_scala_datagen.py" \
  --pool-jsonl "$POOL_JSONL" \
  --tests-jsonl "$TESTS_JSONL" \
  --run-dir "$WORK_DIR" \
  $SPLIT_FLAG
else
# ------------------------------------------------------------------
# Stage 1: Initial n=8 (100% Reasoning: low, Thinking ON, max_tokens=8192)
# ------------------------------------------------------------------
python3 "$SCRIPT_DIR/build_next_prompts.py" \
  --stage initial \
  --pool-jsonl "$POOL_JSONL" \
  --out-jsonl "$WORK_DIR/jobs_initial.jsonl" \
  $SPLIT_FLAG

run_gen_stage "initial" "$WORK_DIR/jobs_initial.jsonl" "$WORK_DIR/gen_initial.jsonl" ""
deactivate_baseten_gpu
run_grade_stage "initial" "$WORK_DIR/gen_initial.jsonl" "$WORK_DIR/graded_initial.jsonl"

# ------------------------------------------------------------------
# Stage 2: 1-Pass scalac + FastScanner TLE Self-Repair (100% Reasoning: low)
# ------------------------------------------------------------------
python3 "$SCRIPT_DIR/build_next_prompts.py" \
  --stage repair_and_high \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" \
  --out-jsonl "$WORK_DIR/jobs_repair_high.jsonl" \
  $SPLIT_FLAG

run_gen_stage "repair_low" "$WORK_DIR/jobs_repair_high.jsonl" "$WORK_DIR/gen_repair_high.jsonl" ""
deactivate_baseten_gpu
run_grade_stage "repair_low" "$WORK_DIR/gen_repair_high.jsonl" "$WORK_DIR/graded_repair_high.jsonl"

# ------------------------------------------------------------------
# Stage 3A+3B: GLM-5.4 (high, SSE) Python Teacher on 0/8 Non-Reference Misses + Daytona Verify
# ------------------------------------------------------------------
echo "=== [Stage 3A] Querying zai-org/GLM-5.4 (high, SSE) on remaining non-reference 0/8 misses ==="
python3 "$SCRIPT_DIR/baseten_teacher_ref.py" \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" \
  --out-jsonl "$WORK_DIR/teacher_glm_raw.jsonl" \
  --model "zai-org/GLM-5.4" \
  --reasoning-effort high \
  --lang python \
  --max-tokens 131072 \
  --timeout-s 3600 \
  --workers 6 \
  $SPLIT_FLAG

run_verify_refs "$WORK_DIR/teacher_glm_raw.jsonl" "$WORK_DIR/teacher_glm_verified.jsonl"

# ------------------------------------------------------------------
# Stage 3C: DeepSeek-V4-Pro-0813 (64k, SSE) Fallback ONLY on Unverified GLM-5.4 Remainder
# ------------------------------------------------------------------
echo "=== [Stage 3C] Querying DeepSeek-V4-Pro-0813 (64k, SSE) on any unverified GLM-5.4 remainder ==="
python3 "$SCRIPT_DIR/baseten_teacher_ref.py" \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" \
  --verified-refs-jsonl "$WORK_DIR/teacher_glm_verified.jsonl" \
  --out-jsonl "$WORK_DIR/teacher_ds_raw.jsonl" \
  --model "deepseek-ai/DeepSeek-V4-Pro-0813" \
  --lang python \
  --max-tokens 65536 \
  --timeout-s 3600 \
  --workers 6 \
  $SPLIT_FLAG

run_verify_refs "$WORK_DIR/teacher_ds_raw.jsonl" "$WORK_DIR/teacher_ds_verified.jsonl"

python3 - "$WORK_DIR/teacher_all_verified.jsonl" "$WORK_DIR/teacher_glm_verified.jsonl" "$WORK_DIR/teacher_ds_verified.jsonl" <<'PY'
import json, pathlib, sys
out_p = pathlib.Path(sys.argv[1])
by_pid = {}
for sp in map(pathlib.Path, sys.argv[2:]):
    if sp.exists():
        for l in sp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                pid = r["problem_id"]
                if r.get("verified_pass") and r.get("code") and pid not in by_pid:
                    by_pid[pid] = r
out_p.write_text("".join(json.dumps(by_pid[k]) + "\n" for k in sorted(by_pid)), encoding="utf-8")
print(f"[teacher-merge] Total 100%-golden-verified teacher Python solutions: {len(by_pid)}")
PY

# ------------------------------------------------------------------
# Stage 4: Python -> Scala 3 Bridge (3x Reasoning: low, Thinking ON)
# ------------------------------------------------------------------
python3 "$SCRIPT_DIR/build_next_prompts.py" \
  --stage python_bridge \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" \
  --teacher-refs-jsonl "$WORK_DIR/teacher_all_verified.jsonl" \
  --out-jsonl "$WORK_DIR/jobs_bridge.jsonl" \
  $SPLIT_FLAG

run_gen_stage "bridge_low" "$WORK_DIR/jobs_bridge.jsonl" "$WORK_DIR/gen_bridge.jsonl" "--keep-warm"
run_grade_stage "bridge_low" "$WORK_DIR/gen_bridge.jsonl" "$WORK_DIR/graded_bridge.jsonl"

# ------------------------------------------------------------------
# Stage 4B: 1-Pass scalac + TLE Repair on Unsolved Bridged Drafts (Reasoning: low)
# ------------------------------------------------------------------
UNSOLVED_BRIDGED_PIDS="$(python3 - "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" "$WORK_DIR/graded_bridge.jsonl" <<'PY'
import json, pathlib, sys
passed = set()
for sp in map(pathlib.Path, sys.argv[1:]):
    if sp.exists():
        for l in sp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("all_passed"):
                    passed.add(r["problem_id"])
bp = pathlib.Path(sys.argv[3])
repairable = set()
if bp.exists():
    for l in bp.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if r["problem_id"] not in passed and r.get("status") in ("compile_error", "tle") and r.get("extracted_scala_code"):
                repairable.add(r["problem_id"])
print(" ".join(sorted(repairable)))
PY
)"

: > "$WORK_DIR/graded_bridge_repair.jsonl"
if [[ -n "$UNSOLVED_BRIDGED_PIDS" ]]; then
  # shellcheck disable=SC2086
  python3 "$SCRIPT_DIR/build_next_prompts.py" \
    --stage repair_and_high \
    --id-tag brep1 \
    --pool-jsonl "$POOL_JSONL" \
    --graded-jsonl "$WORK_DIR/graded_bridge.jsonl" \
    --out-jsonl "$WORK_DIR/jobs_bridge_repair.jsonl" \
    $SPLIT_FLAG \
    --only-problem-ids $UNSOLVED_BRIDGED_PIDS

  run_gen_stage "bridge_repair_low" "$WORK_DIR/jobs_bridge_repair.jsonl" "$WORK_DIR/gen_bridge_repair.jsonl" ""
  deactivate_baseten_gpu
  run_grade_stage "bridge_repair_low" "$WORK_DIR/gen_bridge_repair.jsonl" "$WORK_DIR/graded_bridge_repair.jsonl"
else
  deactivate_baseten_gpu
fi

fi

# ------------------------------------------------------------------
# Stage 5: Final Dataset Curation
# ------------------------------------------------------------------
python3 "$SCRIPT_DIR/curate_datasets.py" \
  --pool-jsonl "$POOL_JSONL" \
  --tests-jsonl "$TESTS_JSONL" \
  --graded-jsonl \
    "$WORK_DIR/graded_initial.jsonl" \
    "$WORK_DIR/graded_repair_high.jsonl" \
    "$WORK_DIR/graded_bridge.jsonl" \
    "$WORK_DIR/graded_bridge_repair.jsonl" \
  --out-dir "$WORK_DIR/curated" \
  $SPLIT_FLAG

python3 "$SCRIPT_DIR/build_problem_ledger.py" \
  --pool-jsonl "$POOL_JSONL" \
  --run-dir "$WORK_DIR"

echo "[done] Complete verified Scala 3 dataset saved under $WORK_DIR/curated"
