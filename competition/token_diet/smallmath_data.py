"""Reconstruct the scored SmallMath input from the pinned public evaluation manifest."""

import hashlib
import json
from urllib.request import urlopen

MANIFEST_URL = (
    "https://huggingface.co/datasets/anxbrt/gpt-oss-20b-token-diet/resolve/"
    "c31e944503cff47d5f61a0418023e6cf55a80c11/eval/manifest.jsonl"
)
MANIFEST_SHA256 = "2cc07ddf74d97f42dd71261f541c7ffe2b43f6e2280ef91256266b97b08ffc92"
ROWS_SHA256 = "c8be27b317c584a0233e589df45aa9b702ea95660e74794e7cba1b6a7a41a322"


def load_smallmath(manifest=None):
    if manifest is None:
        with urlopen(MANIFEST_URL, timeout=60) as response:
            raw = response.read()
    else:
        raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("SmallMath source manifest SHA256 differs from the pinned public revision")
    rows = []
    for line in raw.splitlines():
        record = json.loads(line)
        if record["dataset"] == "smallmath":
            metadata = {key: record[key] for key in ("dataset", "problem_id", "gold")}
            rows.append({
                "source": "smallmath", "problem_id": record["problem_id"], "level": record["level"],
                "prompt": record["prompt"], "solution": json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
            })
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    if len(rows) != 600 or hashlib.sha256(payload).hexdigest() != ROWS_SHA256:
        raise ValueError("Reconstructed SmallMath rows differ from the 600 questions scored in the original run")
    return rows
