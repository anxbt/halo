# Literature Review: Improving an LLM on an Underperforming Programming Language (Applied to `gpt-oss-20b` + Scala 3)

> **Target regime:** `gpt-oss-20b` (20.9B total / 3.6B active MoE, 32 experts top-4, Harmony `analysis`/`final` format), LoRA/RL post-training, **Scala 3** (~34.4% pass@1 at `low` with 32/131 = 24.4% compile errors; ~38.9% at `high` with ~18.3k mean tokens), ~1k–10k examples, **<\$100 compute budget**.  
> **Scope & Verification:** Synthesized across **145 Tavily API calls** (`93 /search`, `45 /extract`, `2 /crawl`, `5 /research` pro) verifying claims directly against extracted papers, technical reports, cookbooks, and practitioner write-ups. Blog-only and preprint-only evidence is explicitly labeled throughout.

---

## 1. TL;DR (5 Key Takeaways)

1. **Naive SFT on ~1k–10k synthetic examples frequently hurts capable (7B–33B+) models.** *No Silver Bullet* (ICPC 2025), *XL-CoGen*, *FPMoE* (directly testing **Scala 3 + QLoRA**), and *Revisiting the Capacity Gap* all report pass@1 **drops** from unfiltered or naive SFT on stronger models; *Agnostics* (ICLR 2026) even found **\$96 of Claude Sonnet 4 SFT distillation achieved 3% vs 15% for direct RLVR (GRPO)**.
2. **Our earlier "SFT on shortest passing trace only" idea is contradicted for length control and pass@1.** *Do NOT Think That Much* (ICML 2025), *QFFT* (NeurIPS 2025), *DIET*, *OpenCodeReasoning* (COLM 2025), and *OpenThoughts3* show `SFT-Shortest` barely cuts tokens or explodes easy-task length, while aggressive pass-only filtering strips out hard problems. **Preference optimization (DPO/RPO) and decoupled/filtered RL (GFPO, DRPO, DLER)**—not shortest-only SFT—deliver Token Diet gains without losing accuracy.
3. **What works best at <\$100 for a ~24% compile-error bottleneck is a 2-to-3 stage Compiler-Verified Pipeline:** (1) small **compiler+test-repaired & idiomatic Scala 3 SFT** warm-up (`Selective Left-Shift` / `CodeRise` / `Structured Text` pattern, ~1k–3k examples + replay), paired with (2) **Error-Focused Offline DPO/RPO** (`Target-DPO` / `Focused-DPO` / `AP2O-Coder` using LCS token masking + H2L `scalac` error curriculum on ~1k–5k pairs), and optionally (3) **Difficulty-Curated LoRA-GRPO/GFPO** (~500–1k mid-difficulty prompts).
4. **Scala 3's failure is Scala 2→3 drift + imperative bias + strict type errors, not lack of reasoning.** *Multi-LCB* benchmarks **`GPT-OSS-20B`** directly and shows Scala is its worst language of 12 (**17–20.5 pp below Python/Java/Kotlin**). *FPEval* shows 88–94% imperative bias (`var`, `return`) even in GPT-4o/GPT-5, *genscalator* (blog pilot) measures a **−17.5 pp** braceless Scala 3 penalty, and `2608.00661` shows `gpt-oss` compile errors are dominated by **type mismatches (`29.4%`)**, not missing imports (`1.0%`).
5. **`gpt-oss-20b` MoE + Harmony has critical engineering traps that silently break standard recipes.** HF PEFT `target_modules="all-linear"` **skips all 19.1B MoE expert parameters** unless `target_parameters` is passed; Unsloth explicitly advises **BF16 LoRA over 4-bit BnB QLoRA** for MoE; *SafeMoE* proves on **`gpt-oss-20b` itself** that unconstrained LoRA causes router drift (−7.9 pp MMLU); splicing `gpt-oss-20b`'s `analysis` trace onto another teacher's `final` code collapses general reasoning; and naive PTQ back to MXFP4/Q4_K_M after BF16 SFT collapses accuracy.

---

## 2. Taxonomy of Approaches

| Approach | Key Papers / Sources | Data Needed | Typical Gain (Verified) | Compute / Cost | Fit for Us (`gpt-oss-20b`, Scala 3, <\$100) |
|---|---|---|---|---|---|
| **Compiler-Verified Repair SFT + Difficulty-Curated GRPO** *(Selective Left-Shift)* | `Selective Left-Shift` (2026 preprint), `Agnostics` (ICLR 2026), `GRAIL` (EMNLP 2026 Findings) | `<1k` verified SFT + `500–5k` I/O test prompts | Julia `44.0→68.6` MultiPL-E (`9.0→39.2` Ag-LCB); Ballerina `4.4→56.0` SFT; GRAIL LoRA-GRPO beats full GRPO | QLoRA/LoRA on 1–8 GPUs; **~\$15–60** | **Excellent (Top Pick).** Closest end-to-end blueprint for <1k–5k prompts; decouples syntax (SFT) from algorithm search (RL). |
| **Error-Focused Offline Preference Optimization** *(Target-DPO / Focused-DPO / AP2O-Coder / CodeDPO)* | `Target-DPO` (EMNLP 2025), `Focused-DPO` (ACL 2025), `AP2O-Coder` (2025), `Structured Text` (2024), `CodeDPO` (2024) | `384–5,000` `(pass, compile/runtime fail)` pairs | CodeLlama-34B `46.2→49.6` (AP2O vs DPO drop); Qwen2.5-Coder-7B HE+ `84.1→87.8` (`5k` Focused-DPO); IEC ST compile `7%→70%` (LoRA, `1k` prompts) | Offline LoRA DPO/RPO on 1×80GB GPU (**~\$5–25**) | **Excellent (Top Pick for Compile Errors).** Directly targets our 24.4% `scalac` compile errors; **must** use LCS/mid-span masking + RPO SFT term (vanilla DPO regresses). |
| **Test-Validated Cross-Lingual Transfer & Bridges** *(MultiPL-T / Bridge-Coder / UniTrans / Kotlin ML Pack)* | `MultiPL-T` (OOPSLA 2024), `Bridge-Coder` (ACL 2025), `UniTrans` (ACL 2024), `Kotlin ML Pack` (2024) | `3k–40k` Python/Java functions + translated tests | StarCoder-15B OCaml `6.9→19.9`; Bridge-Coder M-HE `+18.71`; Kotlin `KExercises` (15k) `+16.15` (beats 4M raw files `+3.1`) | Full MultiPL-T = `~9,984 A100-h`; subsampled 2k–5k w/ repair = **~\$15–40** | **Good as Data Source, Caution on SFT Alone.** Great for creating clean Scala 3 problems/tests from Python/Java; filter for Scala 3 idioms to avoid "Java-in-Scala-2". |
| **Curriculum Self-Refinement & Self-Alignment** *(CodeRise / SelfCodeAlign / ReST-EM / GiFT)* | `CodeRise` (ACL 2026), `SelfCodeAlign` (NeurIPS 2024), `ReST-EM` (2024), `GiFT` (2025) | `1k–2k` diverse curated problems (`k=16–64` rollouts) | `CodeRise` `2k` filtered beats `30k` unfiltered (`71.3% vs 59.8%`); `ReST-EM` APPS `+6.4%` in Iter 1; `SelfCodeAlign` HE+ `45.7→67.1` | 1×80GB GPU sampling + LoRA SFT (**~\$10–35**) | **High Fit (Zero Teacher API Cost).** Ideal for self-distillation on `gpt-oss-20b`, provided we keep `≤1–2` iterations from base and keep hard/high-PPL solutions. |
| **Token-Diet RL / Preference Tuning** *(GFPO / DLER / DRPO / DIET / DPO-Shortest)* | `GFPO` (2025), `DLER` (2025), `DRPO` (ICLR 2026), `DIET` (2025), `Do NOT Think That Much` (ICML 2025) | `1k–40k` prompts or `(short_pass, long_pass)` pairs | `GFPO` LCB `57.7→59.8` (`-36.5%` to `-79.7%` excess len); `DLER` `-69–80%` tokens + accuracy up; `DPO-Shortest` `-20%` tokens | DPO **~\$5–15**; RL/GFPO **~\$25–80** (needs `G≥16`) | **High Fit for Token Diet.** Use `(short_pass, long_pass)` DPO or `DRPO`/`GFPO` positive-only length comparison—**not** `SFT-Shortest`. |
| **Multi-Turn Execution-Feedback RL** *(RLEF / StepCoder / RLTF / EGCA)* | `RLEF` (ICML 2025), `StepCoder` (ACL 2024), `EGCA` (ICLR 2026 WS), `RLTF` (TMLR 2023) | `7.5k–13k` problems + multi-turn sandbox | RLEF-70B CC `27.4→40.1` (`1@3`); EGCA HE/MBPP `78.6/65.4 → 82.1/68.9` | 8×A100 to 288×H100 (**\$500–\$10,000+**) | **Low Fit on Budget.** RLEF hurts single-turn 8B (`11.8→9.7`); `EGCA` compiler-span credit masking is worth borrowing inside single-turn LoRA-GRPO. |
| **Continued Pretraining (CPT)** *(StarCoder2 / Pharo / Qwen2.5-Coder / Domain CPT)* | `LoRA Learns Less` (2024), `Pharo` (2026), `Qwen2.5-Coder` (2024), `Ibrahim et al.` (2024) | `20M–20B+` tokens + `5–25%` replay | `Pharo` CPT+SFT `45.2→52.8` (beats 480B); **CPT alone drops `45.2→27.7`**; 100% code CPT wrecks math `33.2→10.3` | Hundreds to thousands of GPU-hrs (**>\$500**) | **Poor Fit.** LoRA CPT underperforms Full FT; CPT alone hurts completion; `gpt-oss-20b` already compiles ~76% of Scala 3. |
| **Inference-Time / Decoding Aids** *(CodeChemist / SynCode / API Docs RAG / Self-Debug)* | `CodeChemist` (2025), `SynCode` (2024), `API Docs RAG` (2025), `Generative Compilation` (2026) | `0` training examples (test-time compute / cheat-sheet) | `CodeChemist` LCB Lua `+10.9–15.7`; `API Docs RAG` `+83–220%` (only w/ code examples); `SynCode` cuts syntax errs `96%` but `~0` pass@1 gain | `0` training cost; `1–10×` inference cost | **Complement / Data-Gen Booster Only.** Not valid for single-pass `low` eval; `CodeChemist` + example-rich Scala 3 cheat-sheet are great for synthetic data generation. |

---

## 3. Evidence Most Relevant to Scala 3 & `gpt-oss-20b`

### 3.1 Why `gpt-oss-20b` Struggles on Scala 3
* **Direct benchmark confirmation (`Multi-LCB`, `arXiv:2606.20517`):** Across 12 languages, **`GPT-OSS-20B*`** scores Python **63.6%**, Java **62.7%**, Kotlin **62.4%**, and **Scala 43.1%** at Medium (−20.5 pp); Python **46.2%** vs **Scala 29.2%** at Low (−17.0 pp). Note that Multi-LCB used **Scala 2.11.8**, whereas our harness targets **Scala 3.4.2** (where our verified base `gpt-oss-20b` scored 34.35% at `low` with 32/131 = 24.4% compile errors, and 38.93% at `high`).
* **Asymmetric generation vs comprehension (`COBOL-Coder`, `arXiv:2604.03986v1` via blog/preprint):** Even `gpt-oss-120b` scored **98.6% CSR / 89.5% pass@1** reading COBOL→Java, yet collapsed to **19.2% CSR** generating COBOL.
* **`gpt-oss` error signature (`arXiv:2608.00661v1`):** Unlike Qwen/DeepSeek models where missing imports dominate (51–93%), `gpt-oss:120b` makes almost zero import errors (1.0%) and fails primarily on **`Incompatible parameter types` (29.4%)** and **`No attribute` (7.8%)**—structural type errors where ~34% remain unfixed even after 2 rounds of raw feedback.
* **Scala 2 → Scala 3 split & imperative bias:** *FPEval* (EMNLP 2026 Findings) finds **88–94% imperative bias** (`var`, mutable collections, `return`) in Scala outputs even from GPT-4o/GPT-5; *FPMoE* (`2605.27849v1`) notes Scala 3 syntax diverges sharply from Scala 2 pretraining corpora; *genscalator* (blog pilot) measures **−17.5 pp** on braceless Scala 3; *Elixir/AutoCodeBench* (blog analysis) contrasts Elixir's 97.5% union solve rate (stable v1.x) against languages split by major breaking syntax transitions.
* **Formatting / BPE fragility (`TokDrift`, `2510.14972v1`; `2508.13666v1`):** Whitespace and bracket-spacing differences shift code accuracy by up to **−6.33 pp** due to BPE subword misalignment, and formatting eats ~24.5% of tokens. **Do not modify the `o200k_harmony` tokenizer** (*LangMAP* `2606.23566v3` shows zero reliable downstream FT gain at small scale), **do** normalize all training Scala 3 code with `scalafmt`.

### 3.2 Why Naive SFT & Vanilla DPO Often Backfire on Strong/Medium Models
* **Synthetic SFT degradation on stronger models:**
  * *No Silver Bullet* (ICPC 2025): Full SFT on ~40k MultiPL-T data **degraded** `DeepSeek-Coder-33B` on R (30.2→25.3) and Racket (32.5→28.0), while 2-shot/`TransEx` ICL improved it (38.3 / 36.3).
  * *XL-CoGen* (`2509.19918v2`): `GPT-4.1-mini` on Rust degraded monotonically with synthetic FT size: **68.1% (base) → 64.3% (1k) → 59.6% (3k) → 58.0% (10k)**.
  * *FPMoE* (`2605.27849v1`, **Scala 3 + QLoRA**): Naive single-language Scala QLoRA **dropped** Qwen2.5-Coder-3B from **12.62% → 11.65%**, and mixed FP QLoRA dropped it to **11.1%**, whereas language-routed MoE experts jumped to **21.08%** and cut FP violations to 66.2%.
  * *StepCoder* (ACL 2024) & *EGCA* (ICLR 2026 WS): SFT on 7.5k APPS+ problems caused **catastrophic OOD drops** on HumanEval (78.0→55.5 and 78.6→71.9).
  * *Cheater-7b* (repo) & *AkitaOnRails Zig 0.14* (blog): Small narrow SFT (11 tasks × 50 samples) regressed held-out tasks; raw language docs + tiny Q&As produced fluent non-compiling prose.
* **Vanilla DPO regression on repair pairs (`Target-DPO`, EMNLP 2025):** When `(y_chosen, y_rej)` differ by a small compiler fix (~80% shared boilerplate), vanilla DPO/RPO penalizes shared valid tokens and **drops accuracy** (Qwen2.5-Coder-7B avg 43.9% → 41.1%). Masking unchanged LCS tokens in `y_rej` (`Target-RPO`) flipped that to **56.3%** (HumanEval 61.6 → 89.6, LCB 24.1 → 32.6).
* **Naive "SFT on shortest traces" backfires (`Do NOT Think That Much`, `QFFT`, `DIET`, `TLDR`):** Because `<|end|>`/`<|return|>` appears once per trace, `SFT-Shortest` barely reduced tokens (`2,408 → 2,360`), exploded length on easy tasks (`9.2k` on GSM8K in `QFFT`), or dropped Pass@1 (`48.6% → 42.7%` in `DIET`). Meanwhile `OpenCodeReasoning` (COLM 2025) showed filtering strictly to unit-test-passing teacher traces dropped LCB (`54.1% → 47.0%`) by throwing away hard problems!

### 3.3 `gpt-oss-20b` MoE, LoRA & Harmony Format Pitfalls (Verified Directly on `gpt-oss-20b`)
1. **HF PEFT `all-linear` silently misses the experts (OpenAI Cookbook; Unsloth Issue #4193):** 91.4% (19.12B / 20.91B) of `gpt-oss-20b` sits in fused `nn.Parameter` expert tensors (`gate_up_proj`/`down_proj`), not `nn.Linear`. In HF PEFT, you **must** pass `target_parameters` alongside `target_modules="all-linear"`; in Unsloth, verify `adapter_model.safetensors` actually contains `gate_up_projs`/`down_projs`.
2. **Attention-only LoRA is suboptimal AND causes router drift (*Thinking Machines*; *PERFT*; *SafeMoE*):**
   * *LoRA Without Regret* (`thinkingmachines.ai/blog/lora`): Attention-only LoRA consistently loses to MLP/expert LoRA at matched parameter counts; for MoE, scale expert rank by active experts (`r_expert = r_total / active_experts`, so `/ 4` on `gpt-oss-20b`); for RL, very low rank (`r=1–8`) matches Full FT.
   * *SafeMoE* (`2509.22745v1`, **tested on `gpt-oss-20b`**): Even `q,k,v,o` LoRA (`r=8`) shifts upstream states enough to trigger **router drift**, dropping `gpt-oss-20b` MMLU **85.4 → 77.5 (−7.9 pp)**. Keeping the router frozen (*PERFT-E*) or adapting only top-25% Scala-active "hot" experts (*MoE-Sieve* `2603.24044v1`, −71% LoRA params / −50% time, <1 pp loss) stabilizes routing.
   * *Shuttleworth et al.* (`2410.21228v3`): Sequential chained LoRA runs accumulate "intruder dimensions" and forget *more* than Full FT. Train a **single unified adapter** (or carefully merged SFT→DPO/RL) with **10–30% Python/math replay** (*Qwen2.5-Coder* Table 3; *Ibrahim et al.*).
3. **BF16 LoRA vs 4-bit QLoRA & Post-Training Quantization (*Unsloth Docs*; *LMSYS/NVIDIA QAT*):** Unsloth explicitly advises **against 4-bit BnB QLoRA for MoE** ("use bf16 for LoRA", ~44–48GB VRAM, fits easily on 1×80GB A100/H100 or RTX PRO 6000 96GB; OpenAI Cookbook ran 1k examples in **18 min**). And *LMSYS/NVIDIA* (`2025-08-28-gpt-oss-qat`) show BF16 SFT → naive PTQ to MXFP4 drops `gpt-oss-20b` accuracy **98% → 59%** on FalseReject and **99% → 89%** on Multilingual until QAT is run. **Serve merged BF16 (or run QAT).**
4. **Harmony `analysis` + `final` channel rules (*LessWrong*; *OpenAI Harmony*; *Forum #1373859*; *METR*):**
   * **Never splice `gpt-oss-20b`'s own `analysis` trace onto a different teacher's `final` Scala code:** *LessWrong* tested this exact trick on `gpt-oss-20b` (`Reasoning: low`, APPS) and found plan–code mismatch **severely degraded general reasoning** (worsening at higher effort). Always use coherent `(analysis, final)` pairs from the same generation/teacher (or filter mismatches).
   * Always end SFT targets with `<|return|>` (not `<|end|>`, which closes `analysis` and historical turns), include 10–30% short `<500`-token examples + explicit wrap-ups before closing `analysis` to stop 32k repetition loops (`Forum #1373859`, `2611.06095v1`), and **do not pack sequences** (*Open-R1*).
   * **Unverified cross-effort risk:** METR (`2026-04-01`) showed 240–950 `medium`-effort examples shift `gpt-oss-20b` CoT across efforts, **but no study tested whether SFT strictly on `low`-effort data collapses `high`-effort CoT**. Mix `low`/`medium`/`high` (or evaluate all efforts pre/post).

---

## 4. Recommended Pipeline for Us (Ranked)

### Rank 1 (Recommended Core): Compiler-Verified Repair SFT + Error-Focused Preference Optimization (`Selective Left-Shift` + `Target-RPO / AP2O-Coder`)
* **How it works (<\$100):**
  1. **Curate 1,000–2,000 diverse, decontaminated competitive tasks** (25–75% estimated solve rate, not trivial easy ones; per *ReST-EM*, *OpenThoughts3*, *Selective Left-Shift*). Optionally include Scala 3 idiom cheat-sheet with **working code examples** (*API Docs RAG*, *CodeRise*) *during data generation only* to boost yield.
  2. **Self-generate + Compiler-Repair ("Left-Shift"):** Sample `k=8–16` Scala 3.4.2 attempts per problem from `gpt-oss-20b` (mix of `low` and `medium`, plus `high` on harder tasks, or use `gpt-oss-120b` / Python-oracle bridging if yield <25%). On failed compiles, feed `scalac` diagnostics back up to 2–3 repair turns to harvest **both** passing traces and `(failing_compile, repaired_passing)` pairs. Normalize all passing code with `scalafmt` and check plan–code alignment.
  3. **Stage 1 — Light Unified BF16 LoRA SFT (1 epoch, ~1k–2k examples + 20% Python/math replay):** Target attention + hot/scaled MoE experts (`target_parameters`, frozen router, no sequence packing). Keeps length diversity (`low`+`medium`+`high`) instead of shortest-only SFT.
  4. **Stage 2 — Error-Focused DPO/RPO (`Target-RPO` + `AP2O-Coder` + `Token-Diet DPO`, ~1k–3k pairs):**
     * **Compile-repair pairs:** `(repaired_passing, failed_compile)` grouped by `scalac` error frequency (H2L curriculum + small val replay quiz) with **LCS unchanged-token masking on `y_rej`** + RPO SFT term (`α≈0.2–1.0`).
     * **Optional Token-Diet pairs:** `(shortest_passing, longest_passing)` from the same prompt for concise `low`-effort reasoning (`DPO-Shortest` style).
* **Expected gain:** Largest empirical support for cutting compile errors by 30–70% (24.4% → <10–15%) and improving Scala pass@1 by **+5 to +15 pp** without OOD/Python forgetting.
* **Risks & mitigations:** (a) Teacher self-gen yield on hard tasks may be <25% — mitigate with Python-oracle bridge (`Bridge-Coder` / `CodeChemist`) or `gpt-oss-120b` (check Competition Terms first); (b) router drift — freeze router and eval Python/math + all 3 Scala effort levels; (c) naive DPO regression — strictly apply `Target-DPO` LCS masking + RPO SFT anchor.

### Rank 2 (High-Upside Stage 3 Extension): Difficulty-Curated LoRA-GRPO / GFPO (`Selective Left-Shift` + `GRAIL` + `DRPO/GFPO`)
* **How it works:** After Stage 1 (or 1+2), run ~80–150 RL steps on **~500–1,000 mid-difficulty STDIN/STDOUT Scala 3 problems** (`Agnostics` / `Selective Left-Shift`), with `G=16` rollouts, rollout reuse (`μ=2–4`, *Open-R1*), truncation length cap (`DLER`), and **GRAIL gradient-aligned LoRA init**.
* **Reward design (crucial synthesis):** Use **coarse tiered correctness**: `+1.0` iff **all ≥5 unit tests pass**; `-0.3` compiles but fails tests; `-0.6` runtime error; `-1.0` `scalac` compile error (optionally localized to diagnostic line/span per `EGCA`/`RLTF`). **Never** train on compile-only reward (collapses to empty stubs) and **never** use partial test-pass ratios `K/N` (*DeepCoder*). For Token Diet, apply length rewards **only among passing rollouts** (`DRPO` / `GFPO`).
* **Expected gain:** *Selective Left-Shift* gained **+10.7 pp** (Julia) and **+20.4 pp** (Ag-LCB) on top of SFT using just 500 curated problems; *GFPO* gained **+2.1 pp** on LiveCodeBench while cutting excess length **36–80%**.
* **Risks & mitigations:** Rollout compute on 20B MoE across 3–5k tokens can push the \$100 budget (keep `max_tokens≤4k` via `DLER` truncation + `G=8–16` + reuse `μ=2–4`); KL=0 works in *DeepCoder* on 24k prompts, but on 500–1k prompts keep a small KL (`β≈0.01–0.05`) unless reasoning contracts (`2506.11027v3`).

### Rank 3 (Data Scaling / Fallback if Self-Distill Yield Is Too Low): Translated-Test Synthetic Data (`MultiPL-T` + `UniTrans` + `Bridge-Coder`)
* **How it works:** Take 2k–5k high-coverage Python/Java solutions (with executed tests, e.g., TACO / CodeContests / MultiPL-E), use commented Python/Java code as a **bridge** (`Bridge-Coder`), translate into Scala 3 using `gpt-oss-120b` (if Terms allow) or `gpt-oss-20b` + `UniTrans`/`CodeChemist` multi-temp sampling + `scalac` repair, keep passing + `scalafmt`-normalized + IFD-filtered subsets (top 30–40%, *Data-efficient FT*).
* **Expected gain:** *Kotlin ML Pack* got **+14 to +16 pp** with 15k Python→Kotlin exercises; *Bridge-Coder* got **+10.8 to +18.7 pp** on low-resource PLs.
* **Risks & mitigations:** Can breed "Java-in-Scala-2" style or overfit standalone toy functions (*MultiPL-T* / *KExercises* completion drop); mitigate by mixing real competitive I/O tasks and Scala 3 style prompts + compiler-repair DPO.

### Explicitly Not Recommended
* **Continued Pretraining (CPT) alone or with raw docs:** Expensive, hurts realistic completion without SFT (*Pharo* −17.6 pp), wrecks math/general skills without 20–30% replay (*Qwen2.5-Coder*), and *AkitaOnRails* (blog) showed raw docs + toy Q&A fail to produce compilable code.
* **Pure `SFT-Shortest` without preference/RL or replay:** Ineffective or counterproductive for Token Diet (*Do NOT Think That Much*, *QFFT*, *DIET*).
* **CFG Grammar Decoding (`SynCode`) as primary fix:** Eliminates parse errors (>90%) but barely moves pass@1 (3.8%→4.25%), because `gpt-oss` fails on **type/method resolution**, not CFG syntax.

---

## 5. Open Questions & What to Pilot First

### Open Questions in the Literature (Gaps Specific to Us)
1. **Cross-effort transfer on `gpt-oss-20b`:** Nobody has tested whether training `gpt-oss-20b` primarily on `low`/`medium` Scala 3 traces hurts its `high` reasoning mode.
2. **MoE LoRA stability on `gpt-oss-20b` under Target-RPO vs LoRA-GRPO:** *SafeMoE* measured LoRA drift on `gpt-oss-20b` SFT, and *GRAIL* measured dense LoRA-GRPO, but no paper combines `gpt-oss-20b` MoE + `Target-RPO` or `GRAIL` LoRA-GRPO.
3. **Self-distill pass@16 yield on Scala 3:** Whether `gpt-oss-20b` (`34.4%` pass@1 at `low`) yields enough repairable Scala 3 passes without an external teacher (`gpt-oss-120b` / `Bridge-Coder`), and whether Competition Terms allow an external teacher.

### Recommended Minimum-Cost Pilots (Confirm Terms First!)
1. **Free Check First (`\$0`):** Read WhiteCircle Competition Terms on external teachers/datasets, and classify our existing **32/131 `low` base compile errors** by `scalac` error type (type mismatch vs Scala 2 syntax vs missing method vs braceless indentation) to verify our H2L target.
2. **Pilot 1 — Data-Yield & Repair Probe (~50–100 decontaminated problems, ~\$3–6):**
   * Run `gpt-oss-20b` (`k=8` at `low`/`medium`, plus `CodeChemist`-style Python-oracle / Scala 3 cheat-sheet prompt on misses) + up to 2 `scalac` repair turns on our existing Baseten Scala 3.4.2 sandbox.
   * **Go/No-Go metrics:** What % produce ≥1 passing Scala 3 solution? What % of compile failures become repairable pairs? How clean are `(analysis, final)` pairs? If yield <25–30%, pivot to Python-bridge (`Bridge-Coder`) or `gpt-oss-120b` (if Terms allow).
3. **Pilot 2 — Small LoRA Ablation (~1k–2k problems, ~\$10–25 training + 3-seed eval):**
   * Compare **Adapter A:** Unified BF16 LoRA SFT (repaired + idiomatic + replay, mixed efforts) vs **Adapter B:** Adapter A + `Target-RPO` on `(repaired_pass, failed_compile)` (plus optional `(short_pass, long_pass)` pairs).
   * Evaluate on our **131-task Scala 3.4.2 harness across 3 seeds** (to shrink single-seed ±8 pp noise) at both `low` and `high`, **plus** a quick check on Python/math retention so we confirm zero regression.
4. **If Pilot 2 shows strong compile drop + headroom remains:** Test **Stage 3 (`Selective Left-Shift` + `GRAIL` LoRA-GRPO/GFPO)** on 500 mid-difficulty Scala 3 I/O tasks (~\$20–40).

---

## 6. Verified References

*(All URLs below were directly fetched/extracted or verified via Tavily during this review. Preprints and blog-only practitioner sources are marked.)*

### Benchmarks & Scala / `gpt-oss` Failure Analysis
* **Multi-LCB** (2026, preprint `arXiv:2606.20517`): https://ar5iv.labs.arxiv.org/html/2606.20517 | Repo: https://github.com/Multi-LCB/Multi-LCB
* **MultiPL-E** (IEEE TSE 2023): https://arxiv.org/html/2208.08227v4 | Site: https://nuprl.github.io/MultiPL-E/
* **FPEval / FPBench** (*Perish or Flourish?*, EMNLP 2026 Findings): https://aclanthology.org/2026.findings-emnlp.710.pdf | https://arxiv.org/html/2601.02060v1
* **McEval & mCoder** (2024, preprint): https://arxiv.org/html/2406.07436v1
* **Unreliable in Practice? Code Error Study** (2026, preprint): https://arxiv.org/html/2608.00661v1
* **COBOL-Coder** (2026, repo/preprint via blog): https://github.com/COBOL-Coder | https://eurokommerz.at/blog/cobol-modernisation-with-a-local-llm
* **genscalator Scala 3 Braceful vs Braceless Pilot** *(blog-only / pilot)* (2026): https://bjornregnell.se/genscalator/blog/002-braceful-or-braceless-or-the-common-style.html
* **VirtusLab Direct-Style Scala 3** *(blog-only)* (2025/2026): https://virtuslab.com/blog/scala/generating-direct-style-scala-3-applications
* **Elixir / AutoCodeBench Analysis** *(blog-only)* (2025/2026): https://codemyspec.com/blog/why-elixir-is-the-best-language-for-llms

### Low-Resource PL Transfer, Synthetic Data & Warning Studies
* **MultiPL-T** (OOPSLA 2024): https://arxiv.org/html/2308.09895v6
* **No Silver Bullet** (ICPC 2025): https://arxiv.org/html/2501.19085v1
* **XL-CoGen** (2025/2026, preprint): https://arxiv.org/html/2509.19918v2
* **FPMoE** (2026, preprint): https://arxiv.org/html/2605.27849v1
* **Bridge-Coder** (ACL 2025 Findings): https://aclanthology.org/2025.findings-acl.567.pdf | https://arxiv.org/html/2410.18957v1
* **Kotlin ML Pack** (2024, tech report/preprint): https://arxiv.org/html/2405.19250v1
* **CodeRise** (ACL 2026 Findings): https://aclanthology.org/2026.findings-acl.1840.pdf
* **Selective Left-Shift** (2026, preprint): https://arxiv.org/html/2607.07748v1
* **Agnostics** (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/file/819977c0a95458911bbfd9e5b5115018-Paper-Conference.pdf | https://arxiv.org/html/2508.04865v2
* **Magicoder / OSS-Instruct** (ICML 2024): https://arxiv.org/pdf/2312.02120
* **WizardCoder / Evol-Instruct** (ICLR 2024): https://ar5iv.labs.arxiv.org/html/2306.08568
* **WaveCoder** (2024, preprint): https://arxiv.org/html/2312.14187v5
* **SelfCodeAlign** (NeurIPS 2024): https://arxiv.org/html/2410.24198v1
* **Data-efficient LLM FT for Code (IFD + K-Means)** (2025, preprint): https://arxiv.org/html/2504.12687v1
* **UniTrans** (ACL 2024): https://arxiv.org/html/2404.14646v2
* **LANTERN** (2025, preprint): https://arxiv.org/html/2503.22512v2
* **CodeChemist** (2025, preprint): https://arxiv.org/pdf/2510.00501v1
* **Cross-Lingual RACG** (ACL 2026 Findings): https://aclanthology.org/2026.findings-acl.1216.pdf
* **Cross-lingual Transfer in PLs** (TMLR 2025): https://arxiv.org/pdf/2310.16937
* **IRCoder** (ACL 2024): https://arxiv.org/pdf/2403.03894
* **SPEAC** (NeurIPS 2024): https://arxiv.org/html/2406.03636v3
* **Fait** (2025, preprint): https://arxiv.org/html/2503.16913v1
* **Pharo CPT+SFT** (2026, preprint): https://arxiv.org/html/2607.04939v1
* **RTLCoder** (IEEE TCAD 2025) & **ITERTL** (2024/2025, preprint): https://zhiyaoxie.com/files/TCAD25_RTLCoder.pdf | https://arxiv.org/html/2407.12022v3
* **TheoremLlama** (EMNLP 2024) & **Feedback Distillation** (2026, preprint): https://arxiv.org/html/2407.03203v1 | https://ar5iv.labs.arxiv.org/html/2605.30861
* **Haskell Case Study** (FORGE 2024): https://arxiv.org/pdf/2403.15185
* **Synthetic Function Demos** (2025, preprint): https://arxiv.org/html/2503.18760
* **ZigNet / AkitaOnRails Zig 0.14 / Cheater-7b Julia** *(repo / blog-only)*: https://github.com/fulgidus/zignet | https://www.akitaonrails.com/en/2025/05/03/teaching-recent-zig-to-your-llm-training-loras-sort-of | https://github.com/svilupp/Julia-LLM-Leaderboard/blob/main/experiments/cheater-7b-finetune/README.md

### CPT vs SFT vs LoRA, Catastrophic Forgetting, MoE & Tokenization
* **StarCoder 2 & The Stack v2** (2024, tech report): https://arxiv.org/html/2402.19173v1
* **DeepSeek-Coder** (2024, tech report): https://arxiv.org/html/2401.14196v1
* **Qwen2.5-Coder** (2024, tech report): https://arxiv.org/html/2409.12186v3
* **LoRA Learns Less and Forgets Less** (2024, preprint): https://arxiv.org/html/2405.09673v2
* **LoRA vs Full FT: Illusion of Equivalence** (2024, preprint): https://arxiv.org/html/2410.21228v3
* **SFT vs LoRA vs ICL in Data-Scarce Scenarios** (2025, preprint): https://arxiv.org/html/2511.00130v2
* **Continual Pre-Training is (not) What You Need** (2025, preprint): https://arxiv.org/html/2504.13603v1
* **Simple & Scalable CPT Strategies (Replay)** (2024, preprint): https://arxiv.org/html/2403.08763v4
* **Reuse, Don't Retrain** (2024, preprint) & **Replay + Gradient Alignment** (2025, preprint): https://arxiv.org/html/2407.07263v1 | https://arxiv.org/html/2508.01908v1
* **LoRA Without Regret** *(research blog)* (2025): https://thinkingmachines.ai/blog/lora
* **SafeMoE (tests `gpt-oss-20b`)** (2025, preprint): https://arxiv.org/html/2509.22745v1
* **PERFT** (2025, preprint): https://arxiv.org/html/2508.02587
* **MoE-Sieve** (2026, preprint): https://arxiv.org/html/2603.24044v1
* **RA-MoE** (2026, preprint) & **Router Sensitivity** (2026, preprint): https://arxiv.org/html/2605.28306v1 | https://arxiv.org/html/2608.07890v2
* **TokDrift** (2025, preprint), **Hidden Cost of Readability** (2025, preprint), **LangMAP** (2026, preprint), **Quantized LLMs on LRPLs** (2024, preprint): https://arxiv.org/html/2510.14972v1 | https://arxiv.org/html/2508.13666v1 | https://arxiv.org/html/2606.23566v3 | https://arxiv.org/html/2410.14766v1

### Execution / Compiler Feedback RL, Rejection Sampling & Repair DPO
* **Target-DPO** (EMNLP 2025): https://aclanthology.org/2025.emnlp-main.707.pdf
* **Focused-DPO** (ACL 2025 Findings): https://aclanthology.org/2025.findings-acl.498.pdf
* **AP2O-Coder** (2025, preprint): https://arxiv.org/html/2510.02393v4
* **CodeDPO** (2024/2025, preprint): https://arxiv.org/html/2410.05605v2
* **DPO-f+** (2025, preprint): https://arxiv.org/html/2511.01043v1
* **IEC 61131-3 Structured Text Online Compiler DPO** (2024, preprint): https://arxiv.org/pdf/2410.22159
* **GRAIL (LoRA-GRPO init)** (EMNLP 2026 Findings): https://aclanthology.org/2026.findings-emnlp.926.pdf
* **Small-LM LoRA RLVR** (2026, preprint): https://arxiv.org/html/2605.30478v1
* **EGCA** (ICLR 2026 SPOT Workshop): https://arxiv.org/html/2603.16158v1
* **RLEF** (ICML 2025): https://arxiv.org/html/2410.02089v1
* **StepCoder** (ACL 2024): https://arxiv.org/html/2402.01391v2
* **PPOCoder** (2023, preprint) & **RLTF** (TMLR 2023) & **CodeRL** (NeurIPS 2022) & **CodeRL+** (2025, preprint): https://arxiv.org/html/2301.13816v4 | https://arxiv.org/pdf/2307.04349 | https://arxiv.org/pdf/2207.01780 | https://arxiv.org/html/2510.18471v1
* **GRPO for Underrepresented PLs (Prolog/Lisp)** (2025, preprint) & **RLVR Effective Loss** (2025, preprint): https://arxiv.org/html/2506.11027v3 | https://arxiv.org/html/2503.06639v4
* **ReST-EM** (2023/2024, preprint), **PanGu-Coder2** (2023, preprint), **GiFT** (2025, preprint), **STaR** (NeurIPS 2022), **Multi-Turn CodeGen RFT** (2024, preprint): https://arxiv.org/html/2312.06585v4 | https://arxiv.org/html/2307.14936 | https://arxiv.org/html/2502.11466v1 | https://arxiv.org/html/2203.14465v2 | https://arxiv.org/html/2410.08105v1
* **DeepSeek-R1** (2025), **DeepCoder** *(blog)* (2025), **AceCoder** (2025, preprint), **Open-R1 Update #3** *(blog)* (2025): https://arxiv.org/html/2501.12948v1 | https://www.together.ai/blog/deepcoder | https://arxiv.org/html/2502.01718v4 | https://huggingface.co/blog/open-r1/update-3
* **CYCLE** (OOPSLA 2024), **Self-Debug** (ICLR 2024), **InterCode** (NeurIPS 2023), **RustAssistant** (ICSE 2025), **Generative Compilation** (2026, preprint): https://arxiv.org/html/2403.18746v1 | https://ar5iv.labs.arxiv.org/html/2304.05128 | https://ar5iv.labs.arxiv.org/html/2306.14898 | https://arxiv.org/html/2308.05177v1 | https://arxiv.org/pdf/2607.13921
* **SynCode** (2024, preprint) & **DocPrompting** (ACL 2023) & **API Docs RAG** (2025, preprint): https://arxiv.org/html/2403.01632 | https://arxiv.org/html/2207.05987v3 | https://arxiv.org/html/2503.15231v1

### Reasoning Distillation, Token Efficiency & `gpt-oss-20b` Fine-Tuning
* **OpenCodeReasoning** (COLM 2025): https://arxiv.org/pdf/2504.01943v2
* **OpenThoughts3** (2025, preprint): https://arxiv.org/html/2506.04178v1
* **Bespoke-Stratos** *(blog)* (2025) & **Sky-T1** *(blog)* (2025): https://www.bespokelabs.ai/blog/bespoke-stratos-the-unreasonable-effectiveness-of-reasoning-distillation | https://novasky-ai.github.io/posts/sky-t1
* **s1** (EMNLP 2025) & **LIMO** (COLM 2025): https://arxiv.org/html/2501.19393v3 | https://arxiv.org/html/2502.03387
* **Small Models Struggle** (2025, preprint), **Revisiting Capacity Gap** (2026, preprint), **Local Naturalness** (2025, preprint), **Sequence Truncation KD** (2025/2026, preprint), **Execution-Grounded CoT** (EMNLP 2025): https://arxiv.org/html/2502.12143v3 | https://arxiv.org/pdf/2604.08880 | https://arxiv.org/html/2510.03988v1 | https://arxiv.org/html/2512.21002v2 | https://aclanthology.org/2025.emnlp-main.1260.pdf
* **Reasoning-Trace Overflow in Code** (2026, preprint) & **Does More Thinking Pay Off?** (2026, preprint) & **When More Thinking Hurts** (ACL 2026 Findings): https://arxiv.org/html/2611.06095v1 | https://arxiv.org/pdf/2610.36952 | https://arxiv.org/html/2604.10739v1
* **DIET** (2025), **DLER** (2025), **GFPO** (2025), **DRPO** (ICLR 2026), **QFFT** (NeurIPS 2025), **L1** (2025), **TLDR** (2025), **O1-Pruner** (2025), **Thinkless** (2025), **BudgetThinker** (2025), **Do NOT Think That Much** (ICML 2025), **TALE** (ACL 2025 Findings): https://arxiv.org/html/2505.19217v1 | https://arxiv.org/html/2510.15110v1 | https://arxiv.org/pdf/2508.09726 | https://arxiv.org/html/2510.04474v2 | https://proceedings.neurips.cc/paper_files/paper/2025/file/28312c9491d60ed0c77f7fff4ad86dd1-Paper-Conference.pdf | https://arxiv.org/html/2503.04697v2 | https://arxiv.org/html/2505.07961v3 | https://arxiv.org/pdf/2501.12570v2 | https://arxiv.org/html/2505.13379v1 | https://arxiv.org/html/2508.17196v2 | https://arxiv.org/html/2412.21187v2 | https://arxiv.org/pdf/2412.18547
* **OpenAI `gpt-oss` Model Card, Harmony Spec & HF Cookbook** *(official docs)*: https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf | https://cookbook.openai.com/articles/openai-harmony | https://developers.openai.com/cookbook/articles/gpt-oss/fine-tune-transfomers
* **Unsloth `gpt-oss` Docs & Issues #4193/#3593** *(official docs/issues)*: https://unsloth.ai/blog/gpt-oss | https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune/tutorial-how-to-fine-tune-gpt-oss | https://docs.unsloth.ai/basics/faster-moe-training | https://github.com/unslothai/unsloth/issues/4193 | https://github.com/unslothai/unsloth/issues/3593
* **LMSYS / NVIDIA QAT, AWS SageMaker, LessWrong, METR, Cognativ/DEV/Forum** *(official blogs & research notes)*: https://www.lmsys.org/blog/2025-08-28-gpt-oss-qat | https://developer.nvidia.com/blog/fine-tuning-gpt-oss-for-accuracy-and-performance-with-quantization-aware-training | https://aws.amazon.com/blogs/machine-learning/fine-tuning-gpt-oss-20b-for-multilingual-reasoning-on-amazon-sagemaker-hyperpod | https://www.lesswrong.com/posts/fabXad4XGkCgAbXcH/an-empirical-study-of-methods-for-sfting-opaque-reasoning | https://metr.substack.com/p/2026-04-01-fine-tuning-cot-controllability | https://www.cognativ.com/blog/gpt-oss-fine-tuning | https://dev.to/khadimhussain/fine-tuning-gpt-oss-20b-with-unsloth-and-running-it-in-ollama-1nfh | https://community.openai.com/t/finetuning-query-for-gpt-oss/1373859
