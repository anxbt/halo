#!/usr/bin/env bash
set -euo pipefail

# Unified uncapped teacher rescue for the 3 dry-run problems truncated at 64k tokens:
#   Phase A: deepseek-ai/DeepSeek-V4-Pro-0813 (SSE streaming, max_tokens=980000) + Modal sandbox verification
#   Phase B: zai-org/GLM-5.4 (reasoning_effort=high, SSE streaming, max_tokens=980000) fallback on any unverified problem + Modal sandbox verification
#   Phase C: Guarded Scala 3 bridge + 1-pass scalac/TLE repair ONLY on newly verified problems among the 3 targets
#   Phase D: Dataset curation into curated_with_teacher_v3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
DATA_DIR="$WORKSPACE_ROOT/token-diet/scala-data"
WORK_DIR="$DATA_DIR/runs/dryrun50-20261208-192443"
POOL_JSONL="$DATA_DIR/problems_pool.jsonl"
TESTS_JSONL="$DATA_DIR/tests_compacted.jsonl"
MODAL_PROFILE="${MODAL_PROFILE:-anubrat23}"
TARGETS=("lcb:abc374_g" "lcb:arc184_d" "lcb:arc188_d")
PREV=(
  "$WORK_DIR/graded_initial.jsonl"
  "$WORK_DIR/graded_repair_high.jsonl"
  "$WORK_DIR/graded_bridge.jsonl"
  "$WORK_DIR/graded_combined_v2.jsonl"
  "$WORK_DIR/graded_bridge_repair_v2.jsonl"
)

cleanup() {
  set +e
  for aid in $(MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app list 2>/dev/null | awk '/token-diet-scala-(datagen|grader)/ && !/stopped/ {print $1}'); do
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal app stop "$aid" --yes >/dev/null 2>&1
  done
}
trap cleanup EXIT

echo "=== [Phase A] Uncapped DeepSeek-V4-Pro-0813 (SSE streaming) on ${TARGETS[*]} ==="
python3 "$SCRIPT_DIR/baseten_teacher_ref.py" \
  --pool-jsonl "$POOL_JSONL" \
  --graded-jsonl "${PREV[@]}" \
  --out-jsonl "$WORK_DIR/teacher_rem3_ds_raw.jsonl" \
  --model "deepseek-ai/DeepSeek-V4-Pro-0813" --lang python \
  --max-tokens 980000 --timeout-s 10800 --workers 3 \
  --include-existing-ref --only-dryrun \
  --only-problem-ids "${TARGETS[@]}"

DS_CODE_COUNT="$(python3 - "$WORK_DIR/teacher_rem3_ds_raw.jsonl" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
print(sum(1 for r in rows if r.get("code")))
PY
)"

if [[ "$DS_CODE_COUNT" -gt 0 ]]; then
  echo "=== [Phase A.2] Verifying $DS_CODE_COUNT DeepSeek Python candidates in Modal sandbox ==="
  MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run "$SCRIPT_DIR/modal_grade_scala.py" \
    --mode refs --refs-jsonl "$WORK_DIR/teacher_rem3_ds_raw.jsonl" \
    --pool-jsonl "$POOL_JSONL" --tests-jsonl "$TESTS_JSONL" \
    --out-jsonl "$WORK_DIR/teacher_rem3_ds_verified.jsonl"
else
  : > "$WORK_DIR/teacher_rem3_ds_verified.jsonl"
fi

GLM_IDS="$(python3 - "$WORK_DIR/teacher_rem3_ds_verified.jsonl" "${TARGETS[@]}" <<'PY'
import json, pathlib, sys
vp = pathlib.Path(sys.argv[1])
targets = sys.argv[2:]
passed = set()
if vp.exists():
    for l in vp.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get("verified_pass") and r.get("code"):
                passed.add(r["problem_id"])
rem = [t for t in targets if t not in passed]
print(" ".join(rem))
PY
)"

if [[ -n "$GLM_IDS" ]]; then
  echo "=== [Phase B] GLM-5.4 (reasoning_effort=high, SSE streaming) fallback on: $GLM_IDS ==="
  # shellcheck disable=SC2086
  python3 "$SCRIPT_DIR/baseten_teacher_ref.py" \
    --pool-jsonl "$POOL_JSONL" \
    --graded-jsonl "${PREV[@]}" \
    --out-jsonl "$WORK_DIR/teacher_rem3_glm_raw.jsonl" \
    --model "zai-org/GLM-5.4" --reasoning-effort high --lang python \
    --max-tokens 980000 --timeout-s 10800 --workers 3 \
    --include-existing-ref --only-dryrun \
    --only-problem-ids $GLM_IDS

  GLM_CODE_COUNT="$(python3 - "$WORK_DIR/teacher_rem3_glm_raw.jsonl" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
print(sum(1 for r in rows if r.get("code")))
PY
)"

  if [[ "$GLM_CODE_COUNT" -gt 0 ]]; then
    echo "=== [Phase B.2] Verifying $GLM_CODE_COUNT GLM-5.4 Python candidates in Modal sandbox ==="
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run "$SCRIPT_DIR/modal_grade_scala.py" \
      --mode refs --refs-jsonl "$WORK_DIR/teacher_rem3_glm_raw.jsonl" \
      --pool-jsonl "$POOL_JSONL" --tests-jsonl "$TESTS_JSONL" \
      --out-jsonl "$WORK_DIR/teacher_rem3_glm_verified.jsonl"
  else
    : > "$WORK_DIR/teacher_rem3_glm_verified.jsonl"
  fi
else
  echo "=== [Phase B] All 3 problems verified by DeepSeek-V4-Pro-0813; skipping GLM-5.4 fallback ==="
  : > "$WORK_DIR/teacher_rem3_glm_raw.jsonl"
  : > "$WORK_DIR/teacher_rem3_glm_verified.jsonl"
fi

NEW_PIDS="$(python3 - "$WORK_DIR/teacher_rem3_newly_verified.jsonl" "$WORK_DIR/teacher_rem3_ds_verified.jsonl" "$WORK_DIR/teacher_rem3_glm_verified.jsonl" "${TARGETS[@]}" <<'PY'
import json, pathlib, sys
out_p = pathlib.Path(sys.argv[1])
src_paths = [pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])]
targets = set(sys.argv[4:])
by_pid = {}
for sp in src_paths:
    if sp.exists():
        for l in sp.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                pid = r["problem_id"]
                if pid in targets and r.get("verified_pass") and r.get("code") and pid not in by_pid:
                    by_pid[pid] = r
out_p.write_text("".join(json.dumps(by_pid[k]) + "\n" for k in sorted(by_pid)), encoding="utf-8")
print(" ".join(sorted(by_pid)))
PY
)"

: > "$WORK_DIR/graded_bridge_v3.jsonl"
: > "$WORK_DIR/graded_bridge_repair_v3.jsonl"

if [[ -n "$NEW_PIDS" ]]; then
  echo "=== [Phase C] Scala 3 bridge on newly verified problems: $NEW_PIDS ==="
  # shellcheck disable=SC2086
  python3 "$SCRIPT_DIR/build_next_prompts.py" --stage python_bridge \
    --pool-jsonl "$POOL_JSONL" --graded-jsonl "${PREV[@]}" \
    --teacher-refs-jsonl "$WORK_DIR/teacher_rem3_newly_verified.jsonl" \
    --out-jsonl "$WORK_DIR/jobs_bridge_v3.jsonl" --only-dryrun \
    --only-problem-ids $NEW_PIDS

  if [[ "$(wc -l < "$WORK_DIR/jobs_bridge_v3.jsonl" | tr -d ' ')" -gt 0 ]]; then
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run "$SCRIPT_DIR/modal_gen_scala.py" \
      --run-id "dryrun50-20261208-192443-bridge-v3" --jobs-jsonl "$WORK_DIR/jobs_bridge_v3.jsonl" \
      --out-jsonl "$WORK_DIR/gen_bridge_v3.jsonl" --concurrency 96
    MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run "$SCRIPT_DIR/modal_grade_scala.py" \
      --generations-jsonl "$WORK_DIR/gen_bridge_v3.jsonl" --pool-jsonl "$POOL_JSONL" \
      --tests-jsonl "$TESTS_JSONL" --out-jsonl "$WORK_DIR/graded_bridge_v3.jsonl"
  fi

  UNSOLVED_NEW_PIDS="$(python3 - "$WORK_DIR/graded_bridge_v3.jsonl" $NEW_PIDS <<'PY'
import json, pathlib, sys
gp = pathlib.Path(sys.argv[1])
pids = sys.argv[2:]
rows = [json.loads(l) for l in gp.read_text().splitlines() if l.strip()] if gp.exists() else []
passed = {r["problem_id"] for r in rows if r.get("all_passed")}
repairable = {
    r["problem_id"]
    for r in rows
    if r.get("status") in ("compile_error", "tle") and r.get("extracted_scala_code")
}
rem = [pid for pid in pids if pid not in passed and pid in repairable]
print(" ".join(rem))
PY
)"

  if [[ -n "$UNSOLVED_NEW_PIDS" ]]; then
    echo "=== [Phase C.2] 1-pass scalac/TLE repair on unsolved bridged problems: $UNSOLVED_NEW_PIDS ==="
    # shellcheck disable=SC2086
    python3 "$SCRIPT_DIR/build_next_prompts.py" --stage repair_and_high --id-tag brep3 \
      --pool-jsonl "$POOL_JSONL" --graded-jsonl "$WORK_DIR/graded_bridge_v3.jsonl" \
      --out-jsonl "$WORK_DIR/jobs_bridge_repair_v3.jsonl" --only-dryrun \
      --only-problem-ids $UNSOLVED_NEW_PIDS

    if [[ "$(wc -l < "$WORK_DIR/jobs_bridge_repair_v3.jsonl" | tr -d ' ')" -gt 0 ]]; then
      MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run "$SCRIPT_DIR/modal_gen_scala.py" \
        --run-id "dryrun50-20261208-192443-brepair-v3" --jobs-jsonl "$WORK_DIR/jobs_bridge_repair_v3.jsonl" \
        --out-jsonl "$WORK_DIR/gen_bridge_repair_v3.jsonl" --concurrency 96
      MODAL_PROFILE="$MODAL_PROFILE" uvx --from modal modal run "$SCRIPT_DIR/modal_grade_scala.py" \
        --generations-jsonl "$WORK_DIR/gen_bridge_repair_v3.jsonl" --pool-jsonl "$POOL_JSONL" \
        --tests-jsonl "$TESTS_JSONL" --out-jsonl "$WORK_DIR/graded_bridge_repair_v3.jsonl"
    fi
  fi
else
  echo "=== [Phase C] 0 newly verified Python solutions among ${TARGETS[*]}; skipping Modal GPU bridge ==="
fi

echo "=== [Phase D] Curating curated_with_teacher_v3 ==="
python3 "$SCRIPT_DIR/curate_datasets.py" \
  --pool-jsonl "$POOL_JSONL" --tests-jsonl "$TESTS_JSONL" \
  --graded-jsonl "${PREV[@]}" "$WORK_DIR/graded_bridge_v3.jsonl" "$WORK_DIR/graded_bridge_repair_v3.jsonl" \
  --out-dir "$WORK_DIR/curated_with_teacher_v3" --only-dryrun
