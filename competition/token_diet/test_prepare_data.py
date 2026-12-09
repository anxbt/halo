"""CPU checks for the Token Diet dataset boundary."""

import io
import json

import prepare_data
import pytest
from prepare_data import (
    PROMPT_SUFFIX,
    checked_bytes,
    encode_dataset,
    raw_stem,
    read_quarantine,
    stratified_ids,
    word_grams,
)
from smoke_keys import build_smoke_key_checks


def test_grader_reference_is_separate_from_user_message():
    identity = ("example", "original-id")
    prompt = "\nCompute the product of these integers." + PROMPT_SUFFIX
    pool = {identity: {"prompt": prompt, "gold": "gold-marker-only"}}
    row = json.loads(encode_dataset([identity], pool))
    assert row["prompt"] == prompt
    assert json.loads(row["solution"]) == {
        "dataset": "example",
        "problem_id": "original-id",
        "gold": "gold-marker-only",
    }
    assert row["source"] == "example" and row["problem_id"] == "original-id"


def test_prompt_templates_do_not_artificially_create_word_overlap():
    pool_question = {"dataset": "deepmath", "prompt": "\nShort formula 17?" + PROMPT_SUFFIX}
    eval_question = {"dataset": "smallmath", "prompt": "Box your answer.\n\nShort formula 17?"}
    gpqa_question = {"dataset": "gpqa", "prompt": "\nShort formula 17?\n\n(A) Distractor\n(B) Another option"}
    assert raw_stem(pool_question) == raw_stem(eval_question)
    assert word_grams(gpqa_question) == word_grams(pool_question) == {"short formula 17"}
    assert not word_grams({"dataset": "deepmath", "prompt": "\nDifferent?\n" + PROMPT_SUFFIX}) & word_grams(
        pool_question
    )


def test_corrupt_input_rejected(tmp_path):
    modified = tmp_path / "changed.jsonl"
    modified.write_bytes(b"unexpected bytes")
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        checked_bytes(modified, "0" * 64)


def test_hub_rebuild_uses_pinned_inputs_and_rejects_changed_bytes(tmp_path, monkeypatch):
    urls = []

    def changed_file(url, *, timeout):
        urls.append(url)
        return io.BytesIO(b"unexpected bytes")

    monkeypatch.setattr(prepare_data, "urlopen", changed_file)
    with pytest.raises(ValueError, match="Unexpected SHA-256 for pool.jsonl"):
        prepare_data.build_from_hub(tmp_path)
    assert all(f"/resolve/{prepare_data.HF_REVISION}/" in url for url in urls)
    assert len(urls) == 1 + len(prepare_data.HISTORY_SHA)
    assert not list(tmp_path.iterdir())


def test_stratification_awards_remainders_and_breaks_ties_lexically():
    strata = {
        ("b", "easy"): [("b", "1"), ("b", "2"), ("b", "3")],
        ("a", "easy"): [("a", "1"), ("a", "2"), ("a", "3")],
        ("a", "gap"): [("a", "4")],
    }
    assert stratified_ids(strata, 1, 45) == {("a", "2")}
    assert stratified_ids(strata, 3, 45) == {("a", "2"), ("a", "4"), ("b", "3")}


def test_warm_measurement_has_distinct_nonquarantined_prompts_for_all_thirteen_steps():
    keys = build_smoke_key_checks()
    assert len(keys) >= 2 * 13
    assert not keys.keys() & read_quarantine().keys()
    assert keys["aime_hist", "2024-II-11"] == 601
    assert keys["deepscaler", "108"] == 10
