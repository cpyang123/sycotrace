"""Canonical hashing for the resume-vs-recompute contract.

A stage's output key = sha256(canonical json of its config subset
+ its parents' keys + its code version). Hash match -> resume; mismatch ->
fresh keyed directory. Results across different keys are never mixed.
"""

import hashlib
import json
from typing import Any

KEY_LEN = 10


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def short_key(*parts: str) -> str:
    return sha256_hex(*parts)[:KEY_LEN]


def content_hash_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
