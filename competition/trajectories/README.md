# Agent trajectories

The full session files of the coding agents used for this submission. The work ran across three harnesses. Each switch was a deliberate choice, and context moved between them through written handouts.

## Why three harnesses

- **Codex** came first, because the competition came with a large Codex token allowance.
- **Antigravity (Gemini)** came next, when new models launched. As an AI developer I try every new model as it comes out: comparing them on real work is how I learn which workflow is better, rather than staying with the one that already works.
- **Claude Code** finished the work. Codex's weekly limits ran out too fast for the pace of the last days.

## Timeline

| Dates (2026) | Harness | Model | Sessions | What it did |
|---|---|---|---|---|
| Dec 2 to Dec 8 | Codex | GPT-6 family | 37 | Read the competition guide and set up Modal; planned and ran the SmallMath Token Diet run (Halo online GRPO with a length-aware reward); picked checkpoint 250 and made its eval command reproducible |
| Dec 7 to Dec 9 | Antigravity | Gemini 4 Carbon and Gemini 4 Neon, mostly for planning | 7 conversations | Planned the move to coding: a review of a Rust coding RL plan, benchmark curation for low-resource languages, the problem ledger and trace policy, Scala calibration, the full Scala data generation, and a Baseten teacher rescue for hard problems |
| Dec 3 to Dec 11 | Claude Code | Claude Opus 5.5, Sonnet 5.5 subagents | 6, plus subagent runs | Built the Scala data with gpt-oss-120b teacher answers, trained the adaptive-thinking SFT adapters on Modal, ran the 131-problem Scala evaluation and local grading, then the writeup site, the trajectories and the submission |

## Handoffs

When the work moved between harnesses, the outgoing agent wrote a handout of the project state, and the incoming agent started by reading it, with context added by hand. The handouts are in [handoffs/](handoffs/).

## What is here

- `handoffs/`: the handout files, as written.
- `claude-code.tar.zst` and `codex.tar.zst`: the full transcripts, 68,817 events in all, as the harnesses wrote them (JSON lines). Extract with `tar --zstd -xf <file>`. Images and Codex's encrypted reasoning blobs are left out.
- `antigravity-plans/`: Antigravity stores its conversations encrypted on disk and has no export, so its planning is submitted through the eight plans and walkthroughs its agent wrote, as written.

## Scan

Secret-shaped strings, keys in URLs, and personal details (email, local paths, account IDs) are redacted. `trufflehog filesystem` on the redacted set reports no verified secrets; its remaining unverified matches are git commit hashes and session UUIDs.
