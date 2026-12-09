"""Materialize the Token Diet frozen splits, smoke set and production subsets."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

from smoke_keys import build_smoke_key_checks

ASSETS = Path(__file__).resolve().parent
HF_DATASET = "anxbrt/gpt-oss-20b-token-diet"
HF_REVISION = "c31e944503cff47d5f61a0418023e6cf55a80c11"
POOL_SHA = "2035b76d530d620b42efe7e1292ce5675805e2df2e89c5c362d1e8ce79cb8857"
PILOT_SHA = "5f4ebd7dfd5525554304430cebc259c92e8d41e124209834e89b7d7936d3b482"
SMOKE_SHA = "501f46c8016f0bc8cd2a7b1fc080a686f549acfa171f253ad3965f9d99b70de5"
PILOT_QUOTAS = {"deepmath": 32, "dapo": 34, "deepscaler": 15, "aime_hist": 13, "math_train": 6}
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}.\n"
HISTORY_SHA = {
    "aime_hist": "794a2b6c3697ba32a3b413356cc2c36e5df0e84bd48b2f82114c288aef53cd45",
    "dapo": "fa3ce876f1d37f4e09927f46887c648d1567fc6009ee78f5efd826b70b1502fb",
    "deepmath": "0b0cc8108bc2601bb4b00b448f832ab35eed29aa652105a526f029b8d5fd9fcb",
    "deepscaler": "4f5e0452d14cb1d8ed14e6e076a71ab716b1d1c10356086ebe79c30b39c6877d",
    "math_train": "9af2c914397eaab021c9f7658e1bce4f0213b1925b54c8be923ef15a4f08298c",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}. Use {HF_DATASET}@{HF_REVISION}.")
    return data


def key(row):
    return row["dataset"], str(row["problem_id"])


def ordering(seed, item):
    return digest(f"{seed}|{item[0]}|{item[1]}".encode()), item


def ids_sha(ids):
    return digest("".join(f"{s}\t{i}\n" for s, i in sorted(ids)).encode())


def load_strata(history):
    strata = defaultdict(list)
    for source, expected in HISTORY_SHA.items():
        for row in json.loads(checked_bytes(history / f"{source}.json", expected)):
            bucket = row["bucket"]
            if bucket == "none" and "medium" not in row["modes"]:
                bucket = "unretried"
            strata[source, bucket].append((source, str(row["problem_id"])))
    return strata


def proportional_quotas(strata, size):
    population = sum(map(len, strata.values()))
    if population == 0 or not 0 < size <= population:
        raise ValueError("The subset size must be positive and within the available population.")
    shares = {k: divmod(size * len(ids), population) for k, ids in strata.items()}
    quotas = {k: whole for k, (whole, _) in shares.items()}
    remainders = sorted(strata, key=lambda k: (-shares[k][1], k))
    for k in remainders[: size - sum(quotas.values())]:
        quotas[k] += 1
    return quotas


def stratified_ids(strata, size, seed):
    quotas = proportional_quotas(strata, size)
    return {i for k, ids in strata.items() for i in sorted(ids, key=lambda i: ordering(seed, i))[: quotas[k]]}


def split_ids(strata):
    dev = stratified_ids(strata, 600, 42)
    pilot = {
        i
        for source, n in PILOT_QUOTAS.items()
        for i in sorted(set(strata[source, "gap"]) - dev, key=lambda i: ordering(43, i))[:n]
    }
    if ids_sha(pilot) != PILOT_SHA or len(dev) != 600:
        raise ValueError("Pilot identities or the reserved development size changed.")
    return dev, pilot


def read_quarantine():
    with (ASSETS / "quarantine.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    excluded = {(row["source"], row["problem_id"]): row["reason"] for row in rows}
    if len(excluded) != len(rows) or not all(excluded.values()):
        raise ValueError("Every quarantine entry needs a unique identity and a reason.")
    return excluded


def raw_stem(row):
    text = row["prompt"]
    if text.startswith("\n") and text.endswith(PROMPT_SUFFIX):
        return text[1 : -len(PROMPT_SUFFIX)]
    if row["dataset"] == "gpqa":
        stem, separator, _ = text.rpartition("\n(A) ")
    elif row["dataset"] in {"aime_2026", "hmmt_feb_2026", "hmmt_nov_2025", "smallmath"}:
        _, separator, stem = text.partition("\n\n")
    else:
        raise ValueError(f"Unrecognized prompt template for {key(row)}")
    if not separator:
        raise ValueError(f"Missing question delimiter for {key(row)}")
    return stem


def word_grams(row):
    words = re.findall("[a-z0-9]+", raw_stem(row).lower())
    return {" ".join(words[i : i + 13]) for i in range(max(1, len(words) - 12))}


def verify_eval(pool, manifest):
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    if len(rows) != 1391 or len({key(row) for row in rows}) != 1391:
        raise ValueError("Pass the complete 1,391-row local evaluation manifest.")
    grams = {gram for row in rows for gram in word_grams(row)}
    if set(pool).intersection(map(key, rows)) or any(word_grams(r) & grams for r in pool.values()):
        raise ValueError("An evaluation ID or normalized sequence occurs in the pool.")
    return {"questions": len(rows), "shared_ids": 0, "shared_13grams_or_exact_short_stems": 0}


def json_line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def encode_dataset(ids, pool):
    lines = []
    for s, i in ids:
        row = pool[s, i]
        solution = json_line({"dataset": s, "problem_id": i, "gold": row["gold"]})
        lines.append(json_line({"prompt": row["prompt"], "solution": solution, "problem_id": i, "source": s}) + "\n")
    return "".join(lines).encode()


def save(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)


def build_data(pool_path, history, out, eval_manifest):
    pool = {key(row): row for row in map(json.loads, checked_bytes(pool_path, POOL_SHA).splitlines())}
    strata = load_strata(history)
    buckets = {i: bucket for (_, bucket), ids in strata.items() for i in ids}
    if len(pool) != 6000 or set(pool) != set(buckets):
        raise ValueError("The 6,000 originals and their historical difficulty records must agree.")
    dev, pilot = split_ids(strata)
    train = set(pool) - dev
    excluded = read_quarantine()
    if not set(excluded) <= set(pool):
        raise ValueError("A quarantine row is missing from the pool.")
    smoke = build_smoke_key_checks()
    if not set(smoke) <= train - excluded.keys() or any(pool[k]["gold"] != str(v) for k, v in smoke.items()):
        raise ValueError("A smoke question is ineligible or its independently derived key disagrees.")

    groups = {
        "train": sorted(train - excluded.keys(), key=lambda k: ordering(44, k)),
        "dev": sorted(dev - excluded.keys()),
        "smoke": sorted(smoke, key=lambda k: ordering(20261206, k)),
    }
    payloads = {f"{name}.jsonl": encode_dataset(ids, pool) for name, ids in groups.items()}
    if digest(payloads["smoke.jsonl"]) != SMOKE_SHA:
        raise ValueError("The verified smoke dataset bytes have changed.")
    split_buffer = io.StringIO()
    tsv = csv.writer(split_buffer, delimiter="\t", lineterminator="\n")
    tsv.writerow(["source", "problem_id", "split", "historical_bucket", "pilot", "smoke", "eligible"])
    for k in sorted(pool):
        tsv.writerow(
            [*k, "dev" if k in dev else "train", buckets[k], int(k in pilot), int(k in smoke), int(k not in excluded)]
        )
    payloads["split_ids.tsv"] = split_buffer.getvalue().encode()
    report = {
        "dataset": HF_DATASET,
        "revision": HF_REVISION,
        "raw_pool_sha256": POOL_SHA,
        "history_sha256": HISTORY_SHA,
        "id_hash_rule": "SHA-256 of sorted UTF-8 source<TAB>problem_id<LF> records",
        "candidate_split_id_sha256": {"train": ids_sha(train), "dev": ids_sha(dev), "pilot": ids_sha(pilot)},
        "candidate_counts": {"train": len(train), "dev": len(dev), "pilot": len(pilot)},
        "retained": {
            name: {
                "count": len(ids),
                "id_sha256": ids_sha(ids),
                "by_source": dict(Counter(s for s, _ in ids)),
                "by_bucket": dict(Counter(buckets[k] for k in ids)),
            }
            for name, ids in groups.items()
        },
        "excluded": {"train": len(train & excluded.keys()), "dev": len(dev & excluded.keys())},
        "quarantine_sha256": digest((ASSETS / "quarantine.tsv").read_bytes()),
        "local_eval_overlap_check": verify_eval(pool, eval_manifest) if eval_manifest else None,
        "file_sha256": {name: digest(data) for name, data in payloads.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        save(out / name, data)
    save(out / "data_receipt.json", (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    return report


def build_production_data(frozen, out):
    base = json.loads((ASSETS / "data_receipt.json").read_bytes())
    input_hashes = {name: base["file_sha256"][name] for name in ("train.jsonl", "dev.jsonl", "split_ids.tsv")}
    inputs = {name: checked_bytes(frozen / name, sha) for name, sha in input_hashes.items()}
    by_split = {split: defaultdict(list) for split in ("train", "dev")}
    for row in csv.DictReader(io.StringIO(inputs["split_ids.tsv"].decode()), delimiter="\t"):
        if row["eligible"] == "1":
            by_split[row["split"]][row["source"], row["historical_bucket"]].append((row["source"], row["problem_id"]))

    payloads = {}
    subsets = {}
    duplicate_train_ids = set()
    for split, size, seed in (("train", 2600, 45), ("dev", 100, 46)):
        candidates = {}
        seen_prompts = set()
        for line in inputs[f"{split}.jsonl"].splitlines(keepends=True):
            row = json.loads(line)
            identity = (row["source"], row["problem_id"])
            candidates[identity] = line
            if split == "train" and row["prompt"] in seen_prompts:
                duplicate_train_ids.add(identity)
            seen_prompts.add(row["prompt"])
        strata = by_split[split]
        if len(candidates) != base["retained"][split]["count"] or candidates.keys() != {
            i for ids in strata.values() for i in ids
        }:
            raise ValueError(f"The frozen {split} rows and eligible split IDs disagree.")

        if split == "train":
            strata = {k: [i for i in ids if i not in duplicate_train_ids] for k, ids in strata.items()}
        selected = stratified_ids(strata, size, seed)
        if len(selected) != size:
            raise ValueError(f"The {split} subset has {len(selected)} unique IDs instead of {size}.")
        filename = f"{split}-{size}.jsonl"
        payloads[filename] = b"".join(line for i, line in candidates.items() if i in selected)
        subsets[filename] = {
            "count": size,
            "population": sum(map(len, strata.values())),
            "seed": seed,
            "id_sha256": ids_sha(selected),
            "selected_by_source_and_bucket": {
                f"{source}/{bucket}": sum(i in selected for i in ids)
                for (source, bucket), ids in sorted(strata.items())
            },
        }

    report = {
        "dataset": base["dataset"],
        "revision": base["revision"],
        "selection": (
            "Keep the first frozen training row per identical prompt. "
            "Use largest-remainder quotas by source and historical bucket, with lexical ties. "
            "Rank by SHA-256(seed|source|problem_id) within each stratum. Preserve frozen JSONL order."
        ),
        "excluded_duplicate_train_ids": [{"source": s, "problem_id": i} for s, i in sorted(duplicate_train_ids)],
        "input_file_sha256": input_hashes,
        "file_sha256": {
            "dev.jsonl": input_hashes["dev.jsonl"],
            **{name: digest(data) for name, data in payloads.items()},
        },
        "subsets": subsets,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        save(out / name, data)
    save(out / "production_data_receipt.json", (json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
    return report


def build_from_hub(out):
    """Rebuild the files used by the production launcher from the pinned public snapshot."""
    expected = json.loads((ASSETS / "production_data_receipt.json").read_text())
    with TemporaryDirectory() as temp:
        root = Path(temp)
        history = root / "runs/pool-1/pool/problems"
        pool = root / "pool/pool.jsonl"
        paths = [pool, *(history / f"{source}.json" for source in HISTORY_SHA)]
        for path in paths:
            url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}/{path.relative_to(root)}"
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        frozen = root / "frozen"
        build_data(pool, history, frozen, None)
        if build_production_data(frozen, frozen) != expected:
            raise ValueError("Rebuilt splits differ from the production run receipt.")
        out.mkdir(parents=True, exist_ok=True)
        for name, sha in {**expected["file_sha256"], "smoke.jsonl": SMOKE_SHA}.items():
            save(out / name, checked_bytes(frozen / name, sha))
        save(out / "production_data_receipt.json", (frozen / "production_data_receipt.json").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, help="pool/pool.jsonl from the pinned Hub snapshot")
    parser.add_argument("--history", type=Path, help="runs/pool-1/pool/problems from that snapshot")
    parser.add_argument("--out", type=Path, required=True, help="Destination for JSONL files and split manifests")
    parser.add_argument(
        "--eval-manifest", type=Path, help="Local private full manifest for the optional overlap check"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--production-from", type=Path, help="Directory containing the frozen generator outputs")
    mode.add_argument("--from-hub", action="store_true", help="Rebuild the production splits from the public Hub snapshot")
    args = parser.parse_args()
    if args.production_from or args.from_hub:
        if args.pool or args.history or args.eval_manifest:
            parser.error("--production-from and --from-hub take no --pool, --history or --eval-manifest.")
        if args.from_hub:
            build_from_hub(args.out)
        else:
            build_production_data(args.production_from, args.out)
    elif args.pool and args.history:
        build_data(args.pool, args.history, args.out, args.eval_manifest)
    else:
        parser.error("provide --pool and --history or use --production-from or --from-hub")
