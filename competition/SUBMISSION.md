# Token Diet · checkpoint 250

`ft-gpt-oss` · Team lead: @anxbt · Final code: branch `work` of [anxbt/halo](https://github.com/anxbt/halo/tree/work) · Best-use tracks: modal, baseten · [Writeup](https://token-diet-results-review.lovable.app/)

We trained an attention LoRA on `unsloth/gpt-oss-20b-BF16` with Halo online GRPO. The grader awarded credit for a correct final answer, with a small bonus for a shorter correct completion. On independent SmallMath questions, the adapter produced more correct answers within a fixed token budget.

| SmallMath, three decoding seeds | Base | Checkpoint 250 |
|---|---:|---:|
| Correct within 913 generated tokens | 690/1,800 (38.33%) | 750/1,800 (41.67%) |
| Correct at any length | 849/1,800 (47.17%) | 848/1,800 (47.11%) |
| Mean generated tokens across all answers | 830.87 | 647.43 |
| 95th percentile generated tokens | 2,442 | 2,108 |

Both models answered the same 600 questions once per seed, at low reasoning effort on H100 hardware. The budget equals 110% of the base mean, rounded down. Across questions, the paired 95% interval for the change in overall accuracy was −1.50 to +1.44 percentage points. Coding and broader capabilities remain unmeasured.

**Why we stopped.** We allowed up to 1,300 updates. On the same development probe, accuracy fell from 73% at baseline to 65% at step 500 and 55% at step 750. Two successive drops of at least five points triggered a check on all 599 development questions. It confirmed the loss, from 412 correct to 356, and training stopped at 750. We selected checkpoint 250 on development performance (422 correct) before the independent comparison.

**Reproduce.** From the submission checkout, set `MODEL` to the pinned base model ID or the checkpoint directory and `SEED` to 101, 202 or 303. Run once per model and seed. The evaluator uses one H100. The original paired job used two. [Environment and artifacts](token_diet/WRITEUP.md#reproduction)

```bash
bash "${HALO_EVAL_REPO:-.}/competition/token_diet/score_model.sh" --model "${MODEL:?set MODEL to the base or checkpoint}" --seed "${SEED:-101}"
```

**A second result: Scala coding.** A separate adapter, [anxbrt/gpt-oss-20b-token-diet-scala-a60](https://huggingface.co/anxbrt/gpt-oss-20b-token-diet-scala-a60), was trained with Halo SFT to think briefly on problems the model already solves. On 131 Multi-LCB Scala problems, three seeds at high effort, mean output tokens fell from 18,192 to 4,174 (−77%) and pass@1 went from 36.9% to 39.2%, inside the seed noise. Compile errors rose from 9 to 79 of 393. Code: `token_diet_scala_sft/` and `token_diet_scala/`.

**Platforms used.** Modal: Halo GRPO and SFT training on H100s, gpt-oss-20b generation and Scala grading for the 1,150-problem training-data run, and every evaluation run. Baseten: teacher-model inference through Model APIs (GLM-5.4, DeepSeek-V4-Pro and gpt-oss-120b) for Scala data generation, at least 1,073 calls and 22.6M output tokens, about $38 at Baseten's listed rates as estimated by our scripts; plus Rust and Scala test grading in Baseten sandboxes during language selection and early data runs.

**Credits.** Halo, GPT-OSS, Unsloth, TRL, PEFT, vLLM, Math-Verify, MathArena and the five source math datasets are credited in the [writeup](token_diet/WRITEUP.md#materials).

## Acknowledgment

- Rules read and accepted by: @anxbt, 2026-12-05
