#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
DATA_DIR="$WORKSPACE_ROOT/token-diet/scala-data"
WORK_DIR="$DATA_DIR/runs/dryrun50-20261208-192443"
POOL_JSONL="$DATA_DIR/problems_pool.jsonl"
TESTS_JSONL="$DATA_DIR/tests_compacted.jsonl"
MODAL_PROFILE="${MODAL_PROFILE:-anubrat23}"
TEACHER_MODEL="${TEACHER_MODEL:-deepseek-ai/DeepSeek-V4-Pro-0813}"

cleanup() {
  set +e
  echo "[cleanup] Stopping any lingering Modal apps..."
  local app_ids
  app_ids=$(MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app list 2>/dev/null | awk '/token-diet-scala-(datagen|grader)/ && !/stopped/ {print $1}')
  for aid in $app_ids; do
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app stop "$aid" --yes >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT

# 1. Generate Python 3 solutions via Baseten DeepSeek-V4-Pro-0813 (max_tokens=65536; reuses 2 already-passing ones)
python3 "$SCRIPT_DIR/baseten_teacher_ref.py" \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" "$WORK_DIR/graded_bridge.jsonl" \
  --out-jsonl "$WORK_DIR/teacher_baseten_raw.jsonl" \
  --model "$TEACHER_MODEL" \
  --lang python \
  --max-tokens 65536 \
  --include-existing-ref \
  --only-dryrun

# 2. Verify Python syntax (py_compile) + full stdin/stdout hidden test suite inside isolated Modal CPU container
MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
  "$SCRIPT_DIR/modal_grade_scala.py" \
  --mode refs \
  --refs-jsonl "$WORK_DIR/teacher_baseten_raw.jsonl" \
  --pool-jsonl "$POOL_JSONL" \
  --tests-jsonl "$TESTS_JSONL" \
  --out-jsonl "$WORK_DIR/teacher_baseten_verified_v2.jsonl"

# 3. Build (a) Scala 3 bridge prompts for verified teacher solutions AND (b) TLE-repair prompts for initial TLE drafts
python3 "$SCRIPT_DIR/build_next_prompts.py" \
  --stage python_bridge \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" "$WORK_DIR/graded_bridge.jsonl" \
  --teacher-refs-jsonl "$WORK_DIR/teacher_baseten_verified_v2.jsonl" \
  --out-jsonl "$WORK_DIR/jobs_teacher_bridge_v2.jsonl" \
  --only-dryrun

python3 "$SCRIPT_DIR/build_next_prompts.py" \
  --stage repair_and_high \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" \
  --out-jsonl "$WORK_DIR/jobs_init_tle_repair.jsonl" \
  --id-tag "tlerep1" \
  --only-tle \
  --only-dryrun

cat "$WORK_DIR/jobs_teacher_bridge_v2.jsonl" "$WORK_DIR/jobs_init_tle_repair.jsonl" > "$WORK_DIR/jobs_combined_v2.jsonl"
COUNT=$(wc -l < "$WORK_DIR/jobs_combined_v2.jsonl" | tr -d ' ')
if [[ "$COUNT" -gt 0 ]]; then
  MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
    "$SCRIPT_DIR/modal_gen_scala.py" \
    --run-id "dryrun50-20261208-192443-combined-v2" \
    --jobs-jsonl "$WORK_DIR/jobs_combined_v2.jsonl" \
    --out-jsonl "$WORK_DIR/gen_combined_v2.jsonl" \
    --concurrency 96

  MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
    "$SCRIPT_DIR/modal_grade_scala.py" \
    --generations-jsonl "$WORK_DIR/gen_combined_v2.jsonl" \
    --pool-jsonl "$POOL_JSONL" \
    --tests-jsonl "$TESTS_JSONL" \
    --out-jsonl "$WORK_DIR/graded_combined_v2.jsonl"
else
  : > "$WORK_DIR/graded_combined_v2.jsonl"
fi

# 4. If any teacher-bridge Scala draft hit compile_error or tle, run 1 quick repair pass on those
python3 "$SCRIPT_DIR/build_next_prompts.py" \
  --stage repair_and_high \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_combined_v2.jsonl" \
  --out-jsonl "$WORK_DIR/jobs_bridge_repair_v2.jsonl" \
  --id-tag "brep1" \
  --only-dryrun

BCOUNT=$(wc -l < "$WORK_DIR/jobs_bridge_repair_v2.jsonl" | tr -d ' ')
if [[ "$BCOUNT" -gt 0 ]]; then
  MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
    "$SCRIPT_DIR/modal_gen_scala.py" \
    --run-id "dryrun50-20261208-192443-bridge-rep-v2" \
    --jobs-jsonl "$WORK_DIR/jobs_bridge_repair_v2.jsonl" \
    --out-jsonl "$WORK_DIR/gen_bridge_repair_v2.jsonl" \
    --concurrency 96

  MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run \
    "$SCRIPT_DIR/modal_grade_scala.py" \
    --generations-jsonl "$WORK_DIR/gen_bridge_repair_v2.jsonl" \
    --pool-jsonl "$POOL_JSONL" \
    --tests-jsonl "$TESTS_JSONL" \
    --out-jsonl "$WORK_DIR/graded_bridge_repair_v2.jsonl"
else
  : > "$WORK_DIR/graded_bridge_repair_v2.jsonl"
fi

# 5. Re-curate dataset to measure final rescue lift & TLE-repair DPO pairs
python3 "$SCRIPT_DIR/curate_datasets.py" \
  --pool-jsonl "$POOL_JSONL" \
  --tests-jsonl "$TESTS_JSONL" \
  --graded-jsonl "$WORK_DIR/graded_initial.jsonl" "$WORK_DIR/graded_repair_high.jsonl" "$WORK_DIR/graded_bridge.jsonl" "$WORK_DIR/graded_combined_v2.jsonl" "$WORK_DIR/graded_bridge_repair_v2.jsonl" \
  --out-dir "$WORK_DIR/curated_with_teacher_v2" \
  --only-dryrun
