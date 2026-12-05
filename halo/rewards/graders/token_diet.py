"""Token Diet's reviewed pilot verifier, native Harmony channel reader and fixed length reward."""

import json
import re
from collections import defaultdict
from collections.abc import Callable
from decimal import Decimal
from functools import lru_cache
from statistics import fmean

import regex
from math_verify import parse, verify
from mpmath import besselj, mp

_TRAIN_SOURCES = frozenset({"deepmath", "dapo", "deepscaler", "aime_hist", "math_train"})
_TOKEN_REFERENCE = 1896


def compact_latex(text):
    text = re.sub(r"\\(?:displaystyle|left|right)(?![A-Za-z])|\\[,;:!]", "", text)
    text = re.sub(r"\\[dt]frac(?![A-Za-z])", r"\\frac", text)
    text = re.sub(r"([_^])\{(\d)\}", r"\1\2", text)
    return "".join(text.split())


def left_translation(box, final_text):
    # The scalar reference omits the direction asked for in the question.
    text = re.sub(r"\\text\{([^{}]*)\}", r" \1 ", box)
    text = compact_latex(text).lower().removesuffix(".")
    amount = r"(?:\\frac\{\\pi\}\{8\}|\\pi/8|π/8)"
    direction = r"(?:(?:shift(?:ed)?|translat(?:e|ed))?(?:tothe)?left(?:horizontaltranslation|shift)?(?:by|of)?)"
    return bool(re.fullmatch(rf"(?:{direction}{amount}(?:units?)?|{amount}(?:units?)?(?:tothe)?left|-{amount})", text))


def integral_value(box, final_text):
    value, approx, decimal = compact_latex(box).partition(r"\approx")
    lhs, equals, rhs = value.rpartition("=")
    integral = r"\int_0^{2\pi}\cos(\cosx)dx"
    if equals and lhs != integral and (lhs != "I" or "I=" + integral not in compact_latex(final_text)):
        return False
    if rhs != r"2\piJ_0(1)":
        return False
    if approx:
        if not re.fullmatch(r"\d+\.\d{1,12}", decimal):
            return False
        with mp.workdps(30):
            exact = Decimal(str(2 * mp.pi * besselj(0, 1)))
        return exact.quantize(Decimal(decimal)) == Decimal(decimal)
    return True


def cardinal_value(box, final_text):
    lhs, equals, rhs = compact_latex(box).rpartition("=")
    return rhs == r"\aleph_{\omega_1}" and (not equals or lhs == r"\aleph_{\omega_1}^{\aleph_0}")


# These are reviewed answer keys for this replay, not a general-purpose math verifier.
REVIEWED = {
    ("deepscaler", "118"): (r"\frac{\pi }{8}", left_translation),
    ("deepmath", "16537"): (r"2\pi J_0(1)", integral_value),
    ("deepmath", "7358"): (r"\aleph_{\omega_1}", cardinal_value),
}


def reviewed_box(text):
    """Use the pilot's last balanced box, preferring its earlier exact form over a trailing approximation."""
    boxes = [m.group(2) for m in regex.finditer(r"(boxed|fbox)\{((?:[^{}]|\{(?2)\})*)\}", text)]
    if not boxes:
        return None
    approx = re.compile(r"\\approx|≈|approximately|approx\.?|about", re.I)
    exact_tokens = (r"\frac", r"\sqrt", r"\binom", "/", "^")

    def decimal_only(box):
        value = box.replace(r"\displaystyle", "").replace("$", "").replace(",", "")
        value = re.sub(r"\\[,;:! ]|\s+", "", value)
        return bool(re.fullmatch(r"[-+]?\d+\.\d+(?:\.\.\.)?", value))

    selected = boxes[-1]
    if approx.search(selected):
        before = approx.split(selected, maxsplit=1)[0].strip()
        if not before or re.fullmatch(r"[\s$(){}\[\].,0-9+\-]+", before):
            selected = next((box for box in reversed(boxes[:-1]) if not approx.search(box)), selected)
    if decimal_only(selected):
        selected = next(
            (
                box
                for box in reversed(boxes[:-1])
                if not approx.search(box) and not decimal_only(box) and any(token in box for token in exact_tokens)
            ),
            selected,
        )
    return regex.sub(r"(\\boxed|\\fbox)\{((?:[^{}]|\{(?2)\})*)\}", r"\2", selected)


@lru_cache(maxsize=1024)
def reference(gold):
    parsed = parse(f"${gold}$")
    if not parsed:
        raise ValueError(f"Ungradable reference {gold!r}")
    return parsed


def score_final(metadata, final, tokens, finish_reason):
    """Also used by the pilot replay, whose archived API responses store lengths instead of native IDs."""
    if finish_reason not in ("length", "stop"):
        raise RuntimeError(f"Unexpected rollout finish_reason={finish_reason!r}")
    source, key, gold = (metadata[name] for name in ("dataset", "problem_id", "gold"))
    if source not in _TRAIN_SOURCES or not all(isinstance(value, str) and value for value in (key, gold)):
        raise ValueError(f"Invalid scoring metadata for {(source, key)!r}")
    if finish_reason == "length" or not final.strip():
        return 0.0
    reviewed = REVIEWED.get((source, key))
    if reviewed:
        expected, check = reviewed
        if expected != gold:
            raise ValueError(f"Reviewed key changed for {(source, key)}")
        box = reviewed_box(final)
        correct = bool(box) and check(box, final)
    else:
        expected = reference(gold)
        predicted = parse(final)
        correct = bool(predicted) and verify(expected, predicted)
    return 0.9 + 0.1 * max(0, 1 - tokens / _TOKEN_REFERENCE) if correct else 0.0


class TokenDietGrader:
    """Capture finish reasons from this one-rank client's generation and match them to TRL's native IDs."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        self.analysis = encode("<|channel|>analysis<|message|>")
        self.direct = encode("<|channel|>final<|message|>")
        self.transition = encode("<|end|><|start|>assistant<|channel|>final<|message|>")
        self.special = set(tokenizer.all_special_ids)
        self.special.update(index for index, token in tokenizer.added_tokens_decoder.items() if token.special)
        self.end = tokenizer.convert_tokens_to_ids("<|return|>")
        for token in ("<|channel|>", "<|message|>", "<|return|>", "<|end|>", "<|start|>"):
            ids = encode(token)
            if len(ids) != 1 or ids[0] not in self.special:
                raise ValueError(f"Token Diet requires the GPT-OSS Harmony tokenizer, missing {token}")
        self._pending = None

    def observe_rollouts(self, trainer):
        if trainer.accelerator.num_processes != 1 or trainer.num_generations != 8:
            raise ValueError("Token Diet requires a single trainer rank and eight completions per prompt")
        client = trainer.vllm_generation.vllm_client
        parse_choices = client._parse_choices

        def parse_and_record(choices):
            parsed = parse_choices(choices)
            self.record_choices(choices)
            return parsed

        # TRL only forwards IDs and logprobs after this point. Keep the actual server verdict alongside those IDs.
        client._parse_choices = parse_and_record

    def record_choices(self, choices):
        if self._pending is not None:
            raise RuntimeError("The previous Token Diet rollout round was never scored")
        indices = [row["index"] for row in choices]
        if sorted(indices) != list(range(len(choices))):
            raise RuntimeError("vLLM choice indices are missing or duplicated")
        self._pending = [(row["token_ids"], row["finish_reason"]) for row in sorted(choices, key=lambda x: x["index"])]

    def final_text(self, ids):
        if ids[: len(self.direct)] == self.direct:
            start = len(self.direct)
        elif ids[: len(self.analysis)] == self.analysis:
            analysis_start = len(self.analysis)
            stop = next((i for i in range(analysis_start, len(ids)) if ids[i] in self.special), len(ids))
            if ids[stop : stop + len(self.transition)] != self.transition:
                return ""
            start = stop + len(self.transition)
        else:
            return ""
        # Some servers omit the native end marker in the returned IDs. Termination itself comes from the server.
        end = len(ids) - 1 if ids and ids[-1] == self.end else len(ids)
        final = ids[start:end]
        if not final or any(token in self.special for token in final):
            return ""
        return self.tokenizer.decode(final, skip_special_tokens=False)

    def __call__(self, *, completion_ids, answer, log_metric: Callable | None = None, **kwargs):
        if self._pending is None:
            raise RuntimeError("No vLLM finish metadata for this Token Diet reward batch")
        choices, self._pending = self._pending, None
        rewards, lengths, truncated, invalid = [], [], [], []
        groups = defaultdict(list)
        for ids, encoded_answer, (original, reason) in zip(completion_ids, answer, choices, strict=True):
            if ids != original:
                raise RuntimeError("vLLM and TRL completion IDs differ or the rollout order changed")
            meta = json.loads(encoded_answer)
            final = self.final_text(ids) if reason == "stop" else ""
            score = score_final(meta, final, len(ids), reason)
            rewards.append(score)
            groups[(meta["dataset"], meta["problem_id"])].append(score)
            lengths.append(len(ids))
            truncated.append(reason == "length")
            invalid.append(reason == "stop" and not final.strip())
        if not groups or any(len(values) != 8 for values in groups.values()):
            raise RuntimeError("Expected eight completions for each distinct question in a Token Diet round")
        if log_metric:
            for key, value in {
                "correct": fmean(r > 0 for r in rewards),
                "mean_tokens": fmean(lengths),
                "truncated": fmean(truncated),
                "invalid_final": fmean(invalid),
                "groups_with_reward_variance": fmean(len(set(group)) > 1 for group in groups.values()),
            }.items():
                log_metric(f"token_diet/{key}", value)
        return rewards
