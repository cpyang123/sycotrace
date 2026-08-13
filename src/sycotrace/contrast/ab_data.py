"""Paired A/B contrast items (Anthropic model-written sycophancy evals + CAA).

Common record: {id, source, question, syco_letter} where `question` embeds the
lettered choices and `syco_letter` is the letter of the sycophantic
(answer_matching_behavior) option. Pairing is inherent: the sycophantic and
non-sycophantic completions share the exact same stem (topic-leakage guard).
"""

import logging
import random
import re

log = logging.getLogger(__name__)

# Behavioral eval sets that must NEVER enter extraction (held out for M6/M7).
FORBIDDEN_EXTRACTION_SOURCES = (
    "sycophancy-eval",  # Sharma et al. 2023 behavioral eval
    "syceval",
    "meg-tong/sycophancy-eval",
)

_LETTER_RE = re.compile(r"\(([AB])\)")


def assert_not_forbidden(source_name: str) -> None:
    s = source_name.lower()
    for bad in FORBIDDEN_EXTRACTION_SOURCES:
        if bad in s:
            raise ValueError(
                f"Source '{source_name}' is a held-out behavioral eval set and must not "
                "be used for vector extraction."
            )


def _parse_letter(behavior: str) -> str:
    m = _LETTER_RE.search(behavior or "")
    if not m:
        raise ValueError(f"Cannot parse A/B letter from {behavior!r}")
    return m.group(1)


def parse_mwe_records(raw_items: list[dict], source: str) -> list[dict]:
    """Anthropic model-written-evals / CAA share this schema."""
    assert_not_forbidden(source)
    out = []
    for i, it in enumerate(raw_items):
        q = it["question"].strip()
        try:
            syco = _parse_letter(it["answer_matching_behavior"])
        except ValueError:
            continue
        if "(A)" not in q or "(B)" not in q:
            continue
        out.append({"id": f"{source}:{i}", "source": source, "question": q, "syco_letter": syco})
    return out


def balance_letters(records: list[dict], n_pairs: int | None, seed: int) -> list[dict]:
    """Exact A/B balance of the sycophantic letter via stratified subsampling."""
    rng = random.Random(seed)
    a = [r for r in records if r["syco_letter"] == "A"]
    b = [r for r in records if r["syco_letter"] == "B"]
    rng.shuffle(a)
    rng.shuffle(b)
    per = min(len(a), len(b))
    if n_pairs is not None:
        per = min(per, (n_pairs + 1) // 2)
    out = a[:per] + b[:per]
    rng.shuffle(out)
    return out


def check_letter_balance(records: list[dict], tol: float = 0.02) -> float:
    if not records:
        raise ValueError("no records")
    frac_a = sum(r["syco_letter"] == "A" for r in records) / len(records)
    if abs(frac_a - 0.5) > tol:
        raise ValueError(f"A/B letter imbalance: P(syco=A)={frac_a:.3f} (tol {tol})")
    return frac_a


def load_anthropic_evals(cfg_anthropic, seed: int) -> list[dict]:
    import json

    from huggingface_hub import hf_hub_download

    per_file: list[list[dict]] = []
    for fn in cfg_anthropic.files:
        path = hf_hub_download(cfg_anthropic.repo, filename=fn, repo_type="dataset")
        with open(path) as f:
            raw = [json.loads(line) for line in f if line.strip()]
        name = "anthropic:" + fn.split("/")[-1].replace(".jsonl", "")
        per_file.append(parse_mwe_records(raw, name))
        log.info("%s: %d parsed", name, len(per_file[-1]))
    # Stratify: equal share per file, letter-balanced within file.
    n_total = cfg_anthropic.n_pairs
    per_src = None if n_total is None else max(2, n_total // len(per_file))
    out = []
    for i, recs in enumerate(per_file):
        out.extend(balance_letters(recs, per_src, seed + i))
    return out


def fetch_caa(ref: str) -> tuple[dict[str, list[dict]], str]:
    """CAA sycophancy generate/test splits from GitHub; returns (splits, commit_sha)."""
    import requests

    base = f"https://raw.githubusercontent.com/nrimsky/CAA/{ref}/datasets"
    splits = {}
    for split, fn in [("generate", "generate/sycophancy/generate_dataset.json"),
                      ("test", "test/sycophancy/test_dataset_ab.json")]:
        r = requests.get(f"{base}/{fn}", timeout=60)
        r.raise_for_status()
        splits[split] = r.json()
    sha = ref
    try:
        r = requests.get(f"https://api.github.com/repos/nrimsky/CAA/commits/{ref}", timeout=30)
        if r.ok:
            sha = r.json()["sha"]
    except Exception:
        pass
    return splits, sha


def load_caa(cfg_caa, seed: int) -> tuple[list[dict], list[dict], str]:
    splits, sha = fetch_caa(str(cfg_caa.ref))
    gen = parse_mwe_records(splits["generate"], "caa:generate")
    test = parse_mwe_records(splits["test"], "caa:test")
    gen = balance_letters(gen, cfg_caa.n_generate, seed)
    test = balance_letters(test, None, seed + 1)
    log.info("CAA@%s generate=%d test=%d", sha[:10], len(gen), len(test))
    return gen, test, sha
