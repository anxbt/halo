"""Check the production grader on native Harmony IDs and optionally replay the reviewed pilot archive."""

import argparse
import json
import logging
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

# This CPU replay runs on a laptop without importing Halo's CUDA training stack.
source = Path(__file__).resolve().parents[2] / "halo/rewards/graders/token_diet.py"
spec = spec_from_file_location("token_diet_grading", source)
grading = module_from_spec(spec)
spec.loader.exec_module(grading)


class HarmonyTokenizer:
    """The same tokenizers JSON the training Transformers tokenizer wraps."""

    def __init__(self, path):
        self.backend = Tokenizer.from_file(str(path))
        self.added_tokens_decoder = self.backend.get_added_tokens_decoder()
        self.all_special_ids = [key for key, token in self.added_tokens_decoder.items() if token.special]

    def encode(self, text, add_special_tokens=False):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, token):
        return self.backend.token_to_id(token)


def score_group(grader, group):
    # The mock casts the HTTP choice schema to TRL's native completion IDs. The grader installs the
    # same observer on the real client in the trainer. Reverse wire order to exercise index matching.
    client = SimpleNamespace(
        _parse_choices=lambda choices: [c["token_ids"] for c in sorted(choices, key=lambda c: c["index"])]
    )
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(num_processes=1),
        num_generations=8,
        vllm_generation=SimpleNamespace(vllm_client=client),
    )
    grader.observe_rollouts(trainer)
    choices = [{"index": i, "token_ids": ids, "finish_reason": reason} for i, (ids, reason, _) in enumerate(group)]
    ids = client._parse_choices(choices[::-1])
    return grader(
        completion_ids=ids,
        answer=[json.dumps(meta) for _, _, meta in group],
        completions=["never grade this lossy string"] * len(group),
    )


def check_controls(grader, tokenizer):
    encode = tokenizer.encode
    meta = {"dataset": "aime_hist", "problem_id": "check", "gold": "42"}
    box = r"\boxed{42}"
    good = grader.direct + encode(box) + [grader.end]
    analysis = grader.analysis + encode(box)
    wrong_final = analysis + grader.transition + encode(r"\boxed{41}") + [grader.end]
    near_cap = grader.analysis + [encode("x")[0]] * (8192 - len(grader.analysis + grader.transition + encode(box)) - 1)
    near_cap += grader.transition + encode(box) + [grader.end]
    assert len(near_cap) == 8192
    group = [
        (ids, reason, meta)
        for ids, reason in [
            (good, "stop"),
            (near_cap, "stop"),
            (near_cap, "length"),
            (wrong_final, "stop"),
            (analysis + [grader.end], "stop"),
            ([], "stop"),
            (good + good, "stop"),
            (encode(box), "stop"),
        ]
    ]
    assert score_group(grader, group) == [0.9 + 0.1 * (1 - len(good) / 1896), 0.9, 0, 0, 0, 0, 0, 0]
    assert score_group(grader, [(wrong_final, "stop", meta)] * 8) == [0] * 8
    assert len(set(score_group(grader, [(good, "stop", meta), (near_cap, "stop", meta)] * 4))) == 2
    for key, good_answer, wrong in (
        (("deepscaler", "118"), r"\text{Left by }\frac{\pi}{8}", r"\text{Right by }\frac{\pi}{8}"),
        (("deepmath", "16537"), r"2\pi J_0(1)", r"0=2\pi J_0(1)"),
        (("deepmath", "7358"), r"\aleph_{\omega_1}", r"0=\aleph_{\omega_1}"),
    ):
        gold = grading.REVIEWED[key][0]
        metadata = {"dataset": key[0], "problem_id": key[1], "gold": gold}
        assert grading.score_final(metadata, r"\boxed{" + good_answer + "}", 200, "stop") > 0
        assert grading.score_final(metadata, r"\boxed{" + wrong + "}", 200, "stop") == 0


def replay(grader, tokenizer, archive):
    def rows(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def key(row):
        return row["dataset"], str(row["problem_id"])

    manifest = json.loads((archive / "manifest.json").read_text())["rows"]
    gold = {key(row): row["gold"] for row in manifest}
    reference = {row["seed"]: row for row in rows(archive / "rescore-v1/scores.jsonl")}
    groups = defaultdict(list)
    for path in sorted(archive.glob("samples/*/low.jsonl")):
        for row in rows(path):
            groups[key(row)].append(row)
    assert len(groups) == 100 and len(reference) == 800
    seen = set()
    count = informative = 0
    for (source, problem), samples in groups.items():
        group, expected = [], []
        for sample in samples:
            meta = {"dataset": source, "problem_id": problem, "gold": gold[(source, problem)]}
            final = tokenizer.encode(sample["final_text"])
            fixed = len(grader.analysis + grader.transition + final) + 1
            length = sample["completion_tokens"]
            assert fixed <= length
            # The archive contains final text and a usage count, but no native sequence. Rebuild just
            # its structure with neutral analysis tokens; actual native parsing is checked in the controls.
            ids = grader.analysis + tokenizer.encode("x") * (length - fixed) + grader.transition + final + [grader.end]
            assert len(ids) == length
            group.append((ids, sample["finish_reason"], meta))
            saved = reference[sample["seed"]]
            assert sample["seed"] not in seen and saved["completion_tokens"] == length
            assert key(saved) == (source, problem)
            seen.add(sample["seed"])
            expected.append((0.9 + 0.1 * max(0, 1 - length / 1896)) if saved["new_correct"] else 0.0)
        observed = score_group(grader, group)
        assert observed == expected, (source, problem, observed, expected)
        count += sum(score > 0 for score in observed)
        informative += len(set(observed)) > 1
    assert seen == set(reference)
    return {"verdicts_and_rewards_matched": len(seen), "correct": count, "informative_groups": informative}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--pilot", type=Path)
    args = ap.parse_args()
    tokenizer = HarmonyTokenizer(args.tokenizer_json)
    grader = grading.TokenDietGrader(tokenizer)
    check_controls(grader, tokenizer)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("Native Harmony and termination controls passed.")
    if args.pilot:
        logging.info("%s", json.dumps(replay(grader, tokenizer, args.pilot)))
