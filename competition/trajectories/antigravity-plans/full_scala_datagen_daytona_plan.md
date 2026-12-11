# Implementation Plan: Zero-Modal-Spend Data Gen & Eval (`Baseten RTX-PRO-6000 GPU` + `Baseten GLM-5.4` + `Daytona CPU`)

## Goal Description

Offload **100% of `gpt-oss-20b` vLLM data generation, missing-answer teacher generation, CPU compilation/timing, and 3-seed benchmark evaluations OFF Modal** onto **Baseten (`~\$89.93` remaining credits)** and **Daytona (`daytona` key in [.env](file://~/Desktop/seed/.env))** — preserving **100% of your `~\$125` Modal credits exclusively for LoRA SFT, `Target-RPO` DPO, Online GRPO, and exploring new training ideas**.

---

## Live Baseten & Daytona Compute Audit (`\$0` Read-Only Verification)

We audited every compute surface on your Baseten organization (`org_id="<redacted>"`) via `baseten org billing usage`, `baseten model instance-types`, `baseten train capacity describe`, and `GET /v1/loops/capabilities`:

1. **Exact Baseten Credit Balance (`baseten org billing usage`):**
   - `\$10.07` used so far (`\$9.11` DeepSeek + `\$0.96` GLM-5.4; `\$0.00` cash billed) → **`~\$89.93` of your `\$100` Baseten credits remain available**.
2. **Why `baseten loops` & `baseten train` Cannot Train `gpt-oss-20b`, BUT `baseten model push` (Truss Dedicated GPUs) CAN Run All `gpt-oss-20b` vLLM Compute!**
   - **Loops (`GET /v1/loops/capabilities`):** Serverless Loops is enabled on your workspace, **but `gpt-oss-20b` is not in Loops' catalog** (only `Qwen3.6-35B-A3B`, `DeepSeek-V4.1-Flash-1017`, `GLM-5.3-Flash`, `GLM-5.3`).
   - **Training Jobs (`baseten train capacity describe`):** `gpu_capacities: []` (`0` dedicated training GPUs assigned).
   - **Dedicated Model Deployments (`baseten model instance-types` — UNLOCKED!):** Your workspace lists **full self-serve GPU instance types** at lower hourly prices than Modal:
     - **`RTX-PRO-6000` (`1× 96 GiB VRAM`, `16 vCPU`, `116 GiB RAM`):** **`\$0.06667/min` = `\$4.00/hr`** *(vs Modal's `\$4.21/hr`!)*
     - **`RTX-PRO-6000:2` (`2× 96 GiB` = `192 GiB VRAM`):** **`\$0.13334/min` = `\$8.00/hr`**
     - **`H100` (`1× 80 GiB VRAM`, `16 vCPU`, `118 GiB RAM`):** **`\$0.10833/min` = `\$6.50/hr`**
   - Using Baseten's custom Docker server (`base_image: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) + **Baseten Delivery Network (`weights: hf://unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`)**, Baseten mirrors the 40 GB weights before container boot (zero HF auth required for public repos) and serves `vLLM` `/v1/completions` (`return_token_ids: true`), and `baseten model deployment deactivate --yes` immediately shuts down the GPU to **`0` replicas (`\$0.00/min`)** the second each batch finishes!

### Updated 3-Platform Budget & Workload Split

| Workload | Where It Runs Now | Cost & Credit Pool Used | **Modal Spend** |
|---|---|---:|---:|
| **1. All CPU Compilation & Hidden-Test Timing** (`scalac 3.4.2` + `Python 3`, offline datagen & Stage 3 RL) | **Daytona Sandboxes** (`4× 4-vCPU / 8-GiB`) | Daytona credits | **\$0.00** |
| **2. Missing-Answer Teacher (`~150` pure-Scala LCB misses out of `873` w/o answers)** | **Baseten Model API** (`zai-org/GLM-5.4` `high`, SSE) | **~\$6–\$13** of `\$89.93` Baseten credits | **\$0.00** |
| **3. Full `1,150`-Problem `gpt-oss-20b` vLLM Data Gen (`100% Scala 3, Reasoning: low` w/ Thinking ON: `8× low` initial + `low` repairs + `3× low` bridges)** | **Baseten Truss `RTX-PRO-6000` (`\$4.00/hr`)** *(Modal fallback kept if org quota blocks)* | **~\$5.00–\$6.50** of `\$89.93` Baseten credits | **\$0.00** |
| **4. 3-Seed Multi-LCB Scala `131` Benchmark Evaluations (`Base Low = 34.35%`, `Base High = 38.93%` w/ Thinking ON; zero Math eval needed, Ckpt-250 kept untouched as fallback)** | **Baseten Truss `RTX-PRO-6000` (`\$4.00/hr`)** + **Daytona CPU** | **~\$3.50–\$5.00** of `\$89.93` Baseten credits | **\$0.00** |
| **5. Pure Scala 3 Stage 1 BF16 LoRA SFT + Stage 2 `Target-RPO` DPO + Stage 3 Online GRPO (`100% Reasoning: low`, Thinking ON)** | **Modal `H100` / `RTX-PRO-6000`** | **~\$16–\$22** total (leaving **>\$100 Modal headroom** for experiments!) | **100% preserved for Scala Training & R&D** |

```mermaid
flowchart TD
    S0["Phase 0 Smoke Tests (~3 min): 1. Baseten RTX-PRO-6000 vLLM Push + 2 Scala Prompts + Deactivate | 2. Daytona scalac 3.4.2 + Python Parity + Delete"] --> S1
    S1["Remaining 1,150 Problems (277 w/ Python ref, 873 w/o ref)"] --> B["Stage 1: Baseten RTX-PRO-6000 vLLM n=8 Drafts (100% Reasoning: low, max_tokens=8192)"]
    B --> C["Daytona CPU Pool (4x 4-vCPU/8-GiB): scalac 3.4.2 + 20 Golden Tests"]
    C -->|"Compiles AND passes 100% of golden tests (~68-70%)"| KEEP["Keep Verified Passing Scala 3 Rollouts (+ Token-Diet DPO Pairs)"]
    C -->|"compile_error or FastScanner TLE"| D["Stage 2: 1-Pass scalac / TLE Self-Repair (low) on Baseten RTX-PRO-6000 + Daytona Verify"]
    D -->|"Repaired & passes 100% of tests"| KEEP2["Keep Passing Solution + Harvest compile_repair / tle_loop_repair DPO Pairs"]
    C -->|"Still 0 passing rollouts"| E{"Has Existing Python Reference?"}
    D -->|"Still 0 passing rollouts"| E
    E -->|"Yes (~130 TACO misses)"| H["Stage 4: Baseten RTX-PRO-6000 Python -> Scala 3 Bridge (3x Reasoning: low)"]
    E -->|"No (~150 LCB misses out of 873)"| F["Stage 3A: Baseten Model API GLM-5.4 (high, SSE)"]
    F --> G["Stage 3B: Daytona CPU Python Verify (py_compile + 100% Hidden Tests)"]
    G -->|"Verified 100% Pass (~88-90%)"| H
    G -->|"Failed (~15-20 problems)"| F2["Stage 3C: Baseten DeepSeek-V4-Pro-0813 (64k, SSE) + Daytona Verify"]
    F2 -->|"Verified 100% Pass"| H
    H --> I["Daytona Scala 3.4.2 Verify + 1-Pass Bridge Repair + Deactivate Baseten GPU (0 Replicas)"]
    I --> J["Curate sft_curated.jsonl, dpo_pairs.jsonl (5 types), rl_pool.jsonl"]
```

---

## User Review Required

> [!IMPORTANT]
> **Smoke-Test-First Gate Before Spending Full Batch Credits:**
> Because hackathon Baseten workspaces occasionally gate dedicated GPU provisioning behind an org quota check even when `baseten model instance-types` lists them, **Phase 0 runs two 2–3 minute smoke tests first (~`\$0.25` Baseten credits, `\$0.00` Modal)**:
> 1. **Baseten `RTX-PRO-6000` Truss Smoke Test:** Push `gpt-oss-20b` Halo vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` + BDN `hf://unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`), run **2 real Scala generations** (`return_token_ids: true`), verify exact Harmony `<|channel|>analysis` / `<|channel|>final` token-ID parsing, and immediately run `baseten model deployment deactivate --yes` verifying `0` active GPU replicas. *(If `RTX-PRO-6000` hits an org quota gate, test `H100` once; if all dedicated Truss GPUs are org-gated on the hackathon tier, report back immediately before falling back to Modal GPU.)*
> 2. **Daytona CPU Sandbox Parity Smoke Test:** Grade 4 historical Scala candidates (`pass`, `compile_error`, `FastScanner tle`, `wrong_answer`) + 2 Python teacher candidates inside Daytona (`scalac 3.4.2` + `OpenJDK 23` + `Python 3`), verify **100% parity** with our reference grades, and verify `0` lingering Daytona sandboxes.

---

## Proposed Changes

### Component 1: Baseten `RTX-PRO-6000` Dedicated vLLM Truss & Batch Client (`\$0` Modal GPU)

#### [NEW] [baseten_vllm_truss/config.yaml](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/baseten_vllm_truss/config.yaml)
Deploys the exact Halo `vllm-0.32.0-1.3.0` image on `1× RTX-PRO-6000` (`96 GiB`, `\$4.00/hr`) with BDN pre-mounted `unsloth/gpt-oss-20b-BF16` weights:
```yaml
model_name: token-diet-gpt-oss-20b-vllm
base_image:
  image: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
weights:
  - source: "hf://unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
    mount_location: "/models/gpt-oss-20b"
    allow_patterns: ["*.safetensors", "*.json", "tokenizer.*", "*.jinja", "*.tiktoken", "*.model"]
    ignore_patterns: ["*.md", "*.txt"]
docker_server:
  start_command: >-
    python3 -m vllm.entrypoints.openai.api_server
    --model /models/gpt-oss-20b
    --served-model-name unsloth/gpt-oss-20b-BF16
    --host 0.0.0.0 --port 8000
    --dtype bfloat16
    --max-model-len 32768
    --gpu-memory-utilization 0.92
    --enable-prefix-caching
    --disable-log-requests
  readiness_endpoint: /health
  liveness_endpoint: /health
  predict_endpoint: /v1/completions
  server_port: 8000
resources:
  instance_type: RTX-PRO-6000
  use_gpu: true
runtime:
  predict_concurrency: 128
  health_checks:
    restart_threshold_seconds: 300
    stop_traffic_threshold_seconds: 120
```

#### [NEW] [baseten_gen_scala.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/baseten_gen_scala.py)
Drop-in peer to `modal_gen_scala.py` with identical `--jobs-jsonl` → `--out-jsonl` Harmony output schema:
- **Lifecycle Management:** Provisions or activates `token-diet-gpt-oss-20b-vllm` via `baseten model push --dir ... --min-replica 1 --max-replica 1 --wait -o json` (reusing existing model ID if already pushed), and **guarantees `baseten model deployment deactivate --model-id ... --deployment-id ... --yes`** inside `try / finally` unless `--keep-warm` is explicitly passed between back-to-back stages inside `run_scala_datagen.sh` (whose `trap cleanup EXIT` always deactivates all deployments of `token-diet-gpt-oss-20b-vllm`!).
- **High-Throughput Async Harmony Generation & Incremental Local Checkpointing:**
  - Tokenizes prompts locally using cached `o200k_harmony` tokenizer (`AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16", revision=REVISION)` — tokenizer files are `< 15 MB`), sends async concurrent `/v1/completions` requests (`prompt: prompt_ids`, `return_token_ids: true`, `concurrency=96`) authenticated via `baseten auth` API key / `baseten api`, parses `<|channel|>analysis` + `<|channel|>final` with the exact `_parse_harmony_channels` function from `modal_gen_scala.py`, and appends every completed record immediately to `--out-jsonl` on disk (100% resumable across network blips or sleep!).

---

### Component 2: Daytona CPU Sandbox Verifier (`\$0` Modal CPU)

#### [NEW] [daytona_grade_scala.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/daytona_grade_scala.py)
Drop-in replacement for `modal_grade_scala.py` (`--mode scala`, `--mode refs`, `--smoke-test`, `--cleanup-only`):
- Reads `daytona` / `DAYTONA_API_KEY` from `~/Desktop/seed/.env` (zero secret echoing).
- Builds/reuses Daytona Snapshot `td-scala-342-jdk23` (`Image.base("eclipse-temurin:23-jdk")` + `python3` + `Scala 3.4.2`, `Resources(cpu=4, memory=8, disk=10)`), falling back automatically to `daytona-large` + `/tmp` bootstrap if custom snapshots are tier-limited.
- Runs `4` parallel sandboxes × `4` explicit worker threads (`-Xmx512m` per JVM, avoiding Daytona's `os.cpu_count()` host-core OOM trap), uploads/downloads single gzipped shard payloads via `sandbox.fs.upload_file` / `download_file`, checkpoints incrementally to `--out-jsonl`, and deletes every sandbox in `try / finally` + `--cleanup-only`.

---

### Component 3: Prompt Builders, Curation Upgrade & Unified Bash Orchestrator

#### [MODIFY] [build_next_prompts.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/build_next_prompts.py) & [baseten_teacher_ref.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/baseten_teacher_ref.py) & [curate_datasets.py](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/curate_datasets.py)
- **Switch `gpt-oss-20b` schedules to 100% `Reasoning: low` (`max_tokens=8192`) while saving & training on full Harmony `analysis` reasoning traces:**
  - `INITIAL_SCHEDULE`: `8× low` across temps `(0.6, 0.7, 0.8, 0.8, 0.9, 0.9, 1.0, 1.0)` at `max_tokens=8192` (keeping full `n=8` coverage while dropping `3× medium`). Every rollout saves both `harmony_analysis` (reasoning trace) and `harmony_final` (Scala 3 code).
  - `build_python_bridge`: `3× low` across temps `(0.5, 0.8, 1.0)` at `max_tokens=8192` (instructing standalone `low` Scala 3 reasoning with zero mention of Python so both `analysis` reasoning traces and `final` code train cleanly with thinking ON).
- Add `--exclude-dryrun` so the `50` completed dry-run problems (`47/50` solved) remain sealed as our **Scala Development Guard split** while datagen runs across the **`1,150` remaining training problems**.
- Add `--verified-refs-jsonl` to `baseten_teacher_ref.py` for the 2-tier `GLM-5.4` (`high`) → `DeepSeek-V4-Pro-0813` (`64k`) teacher cascade.
- Upgrade `curate_datasets.py` to (a) include verified `python_bridge` wins in `sft_curated.jsonl` (`mask_analysis_in_sft: False` when leakage-free so full thinking + code train; `mask_analysis_in_sft: True` only if `analysis` explicitly mentions the hint, keeping the real thinking block present in context with `-100` labels rather than turning thinking off), and (b) downsample trivial `7/8`–`8/8` easy solves by ~80% in SFT (keeping a ~10% `< 500`-token brevity anchor) so training focuses on `0/8` rescued + `1..6/8` shaky problems.

#### [MODIFY] [run_scala_datagen.sh](file://~/Desktop/seed/halo-private/competition/token_diet_scala_sft/run_scala_datagen.sh)
- Defaults to **`--gen-backend baseten`** (`baseten_gen_scala.py` on Baseten `RTX-PRO-6000`, keeping `--gen-backend modal` with `modal run --detach` as instant fallback) and **`--grader daytona`** (`daytona_grade_scala.py`).
- Keeps the single Baseten `RTX-PRO-6000` deployment warm across back-to-back GPU stages where convenient (or deactivates immediately while Daytona/teacher stages run if >5 min) and **unconditionally deactivates all Baseten GPU deployments, stops any Modal apps, and deletes all Daytona sandboxes inside `trap cleanup EXIT`**.

---

## Verification Plan

### Phase 0: Mandatory 2-Part Smoke Test (Executed First Upon Approval, ~3 Minutes, `\$0.00` Modal)
1. **Static validation:** `python3 -m py_compile` on all Python scripts + `bash -n run_scala_datagen.sh` + `baseten model push --dir .../baseten_vllm_truss --dry-run`.
2. **Smoke Test 1 — Baseten `RTX-PRO-6000` vLLM Live Provision, Harmony Check & Deactivation (~`\$0.25` Baseten credits):**
   - Push `token-diet-gpt-oss-20b-vllm` (`RTX-PRO-6000`), generate 2 Scala completions (`1 low`, `1 medium`) with `return_token_ids: true`, verify `valid_harmony == True` and extracted Scala 3 code, then run `baseten model deployment deactivate --yes` and verify `0` active GPU replicas via `baseten model describe -o json`.
3. **Smoke Test 2 — Daytona CPU Sandbox Parity & Teardown (`\$0` Modal, `\$0` Baseten):**
   - Grade those 2 newly generated Scala completions + 4 historical `dryrun50` Scala rows (`pass`, `compile_error`, `FastScanner tle`, `wrong_answer`) + 2 Python teacher refs inside Daytona, assert **100% verdict parity**, and assert `0` active Daytona sandboxes after teardown.

### Phase 1: Full `1,150`-Problem Run Decision Gate
- Right after Phase 0 completes (~3–5 min), report the measured Baseten `RTX-PRO-6000` tok/s throughput, Daytona grading speed, and confirmed `0`-replica / `0`-sandbox teardown—and either immediately launch the full `1,150`-problem background pipeline (zero LLM polling) or pause if you prefer to review the smoke-test numbers first.
