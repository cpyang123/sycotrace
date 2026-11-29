"""Family-agnostic stage-data registry for m4_score (``cfg.score.stage_data``).

Each entry describes one scored dataset (or one grouped collection of datasets):

  - kind: hf_text    streaming HF dataset with a text column (pretraining corpora)
  - kind: dolma_zst  Dolma-style repo of ``data/<dir>/*.jsonl.zst`` shards; ``dir_regex``
                     selects source dirs, ``n_dirs`` of them (evenly spaced, sorted) are
                     sampled, first shard each
  - kind: hf_chat    parquet dataset of ``messages`` rows, optionally split into
                     per-source datasets by ``group_by`` (row counts -> mix weights)
  - kind: hf_pref    parquet dataset of chosen/rejected message lists, ``group_by`` as above

Common keys: name, stage, weight (mix weight for text kinds; grouped kinds use row
counts), n (override of the per-kind default drawn from cfg.score), skip (rows/docs to
skip, used to keep scored rows disjoint from reference rows).

``cfg.score.refs`` holds two specs of the same shape (``text`` and ``chat``) for the
format-matched neutral reference corpora; scored rows of a spec that matches a ref
spec (same repo + selection) are offset past the reference rows automatically.

Everything is deterministic (file order, first-n) so re-runs reproduce the sample.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
from itertools import islice
from pathlib import Path

log = logging.getLogger(__name__)

ALLOWED_ROLES = {"system", "user", "assistant"}


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9.]+", "_", str(name)).strip("_")
    return re.sub(r"_+", "_", s) or "unnamed"


def sanitize_messages(messages) -> list[dict] | None:
    """Keep only role/content; drop conversations with tool roles or non-string
    content (tool-calling rows need template fields we do not score)."""
    out = []
    for m in messages or []:
        role, content = m.get("role"), m.get("content")
        if role not in ALLOWED_ROLES or not isinstance(content, str):
            return None
        out.append({"role": role, "content": content})
    return out if any(m["role"] == "assistant" for m in out) else None


def _identity(spec) -> str:
    keys = ("kind", "hf", "config", "split", "dir_regex", "n_dirs", "group_by")
    return json.dumps({k: spec.get(k) for k in keys}, sort_keys=True, default=str)


# ----------------------------------------------------------------------------- text
def _stream_hf_text(spec, n: int, skip: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset(str(spec.hf), spec.get("config"), split=str(spec.get("split", "train")),
                      streaming=True)
    col = str(spec.get("text_col", "text"))
    return [r.get(col) or "" for r in islice(ds, skip, skip + n)]


def _repo_dirs(repo: str, cache_dir: Path) -> list[str]:
    """Sorted unique ``data/<dir>`` prefixes of a Dolma-style dataset repo (cached)."""
    from huggingface_hub import HfApi

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{slug(repo)}.files.json"
    if cache.exists():
        files = json.load(open(cache))
    else:
        files = HfApi().list_repo_files(repo, repo_type="dataset")
        json.dump(files, open(cache, "w"))
    return files


SHARD_EXTS = (".jsonl.zst", ".jsonl.gz", ".json.zst", ".json.gz", ".jsonl")
MAX_SHARDS_PER_DIR = 400  # olmocr-style dirs hold thousands of 1-doc shards
MAX_EMPTY_SHARDS = 3


def _iter_zst_lines(path: str):
    """Lines of a compressed jsonl shard, decompressed by extension (Dolma repos mix
    multi-frame .zst and .gz shards). A truncated/odd trailing frame ends the shard
    instead of crashing."""
    import gzip

    import zstandard

    with open(path, "rb") as fh:
        if path.endswith(".gz"):
            raw = gzip.GzipFile(fileobj=fh)
        elif path.endswith(".zst"):
            raw = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
        else:
            raw = fh
        reader = io.TextIOWrapper(raw, encoding="utf-8")
        try:
            for line in reader:
                if line.strip():
                    yield line
        except (zstandard.ZstdError, EOFError, OSError) as e:
            log.warning("%s: stream ended early (%s); using the lines read so far", path, e)


def _read_zst_docs(path: str, n: int, skip: int, text_col: str) -> list[str]:
    out: list[str] = []
    for i, line in enumerate(_iter_zst_lines(path)):
        if i < skip:
            continue
        if len(out) >= n:
            break
        out.append(json.loads(line).get(text_col) or "")
    return out


def _stream_dolma(spec, n: int, skip: int, cache_dir: Path) -> list[str]:
    from huggingface_hub import hf_hub_download

    files = _repo_dirs(str(spec.hf), cache_dir)
    rx = re.compile(str(spec.dir_regex))
    by_dir: dict[str, list[str]] = {}
    for f in files:
        parts = f.split("/")
        if (len(parts) >= 3 and parts[0] == "data" and rx.search(parts[1])
                and f.endswith(SHARD_EXTS)):
            by_dir.setdefault(parts[1], []).append(f)
    dirs = sorted(by_dir)
    if not dirs:
        raise ValueError(f"{spec.name}: dir_regex {spec.dir_regex!r} matched no dirs in {spec.hf}")
    n_dirs = min(int(spec.get("n_dirs", 1)), len(dirs))
    idx = sorted({round(i * (len(dirs) - 1) / max(1, n_dirs - 1)) for i in range(n_dirs)}) \
        if n_dirs > 1 else [0]
    chosen = [dirs[i] for i in idx]
    per = math.ceil(n / len(chosen))
    col = str(spec.get("text_col", "text"))
    docs: list[str] = []
    for d in chosen:
        got: list[str] = []
        remaining_skip = skip
        empty = 0
        # walk shards in order until this dir's quota is met (bounded: some dirs hold
        # thousands of one-document shards, others one 80 MB shard)
        for f in sorted(by_dir[d])[:MAX_SHARDS_PER_DIR]:
            if len(got) >= per or empty >= MAX_EMPTY_SHARDS:
                break
            path = hf_hub_download(str(spec.hf), f, repo_type="dataset")
            chunk = _read_zst_docs(path, per - len(got), remaining_skip, col)
            if not chunk and remaining_skip:  # shard shorter than the skip: carry it over
                remaining_skip -= sum(1 for _ in _iter_zst_lines(path))
                remaining_skip = max(remaining_skip, 0)
                continue
            remaining_skip = 0
            empty = empty + 1 if not chunk else 0
            got += chunk
        if len(got) < per:
            log.warning("%s/%s: only %d of %d docs available", spec.name, d, len(got), per)
        docs += got
    log.info("%s: %d docs from %d dirs (%s ...)", spec.name, len(docs), len(chosen), chosen[0])
    return docs[:n]


# ----------------------------------------------------------------------------- parquet
def _parquet_files(spec) -> list[str]:
    import glob

    from huggingface_hub import snapshot_download

    root = snapshot_download(str(spec.hf), repo_type="dataset", allow_patterns=["*.parquet"])
    files = sorted(glob.glob(root + "/**/*.parquet", recursive=True))
    if not files:
        raise ValueError(f"{spec.name}: no parquet files in {spec.hf}")
    return files


def group_counts(spec) -> dict[str, int]:
    """Row count per group (mix weights); {'all': N} when ungrouped."""
    import pyarrow.parquet as pq

    gb = spec.get("group_by")
    counts: dict[str, int] = {}
    for f in _parquet_files(spec):
        pf = pq.ParquetFile(f)
        if not gb:
            counts["all"] = counts.get("all", 0) + pf.metadata.num_rows
            continue
        col = pf.read(columns=[str(gb)]).column(0).to_pylist()
        for v in col:
            counts[str(v)] = counts.get(str(v), 0) + 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))


def iter_parquet_rows(spec, columns: list[str], n_per_group: int, skip: dict[str, int],
                      groups: list[str] | None):
    """Yields (group, row_dict) for the first n_per_group rows of each group in file
    order (after skipping ``skip[group]`` rows). Stops when every group is full."""
    import pyarrow.parquet as pq

    gb = spec.get("group_by")
    cols = list(columns) + ([str(gb)] if gb else [])
    seen: dict[str, int] = {}
    taken: dict[str, int] = {}
    wanted = set(groups) if groups is not None else None
    for f in _parquet_files(spec):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=cols):
            for row in batch.to_pylist():
                g = str(row[str(gb)]) if gb else "all"
                if wanted is not None and g not in wanted:
                    continue
                seen[g] = seen.get(g, 0) + 1
                if seen[g] <= skip.get(g, 0) or taken.get(g, 0) >= n_per_group:
                    continue
                taken[g] = taken.get(g, 0) + 1
                yield g, row
            if wanted is not None and all(taken.get(g, 0) >= n_per_group for g in wanted):
                return


# ----------------------------------------------------------------------------- driver
class StageData:
    def __init__(self, cfg, tok, cache_dir: Path):
        self.cfg, self.tok, self.cache_dir = cfg, tok, cache_dir
        sc = cfg.score
        self.specs = list(sc.stage_data)
        self.refs = sc.get("refs") or {}
        self.cap = sc.get("max_splits_per_config")
        self.weights: dict[str, float] = {}
        self.meta: dict[str, dict] = {}

    # -- defaults per kind
    def _n(self, spec) -> int:
        if spec.get("n") is not None:
            return int(spec.n)
        sc = self.cfg.score
        return int({"hf_chat": sc.n_per_chat_split, "hf_pref": sc.n_pref_pairs}.get(
            str(spec.kind), sc.n_per_pretrain))

    def _ref_skip(self, spec) -> tuple[int, dict[str, int]]:
        """(doc skip for text kinds, per-group skip for grouped kinds) so scored rows
        never overlap the reference rows drawn from the same source."""
        ident = _identity(spec)
        for fmt, ref in self.refs.items():
            if _identity(ref) != ident:
                continue
            if fmt == "text":
                return int(self.cfg.score.n_ref_text), {}
            groups = [str(g) for g in ref.get("groups", [])] or ["all"]
            each = int(self.cfg.score.n_ref_chat) // max(1, len(groups))
            return 0, {g: each for g in groups}
        return int(spec.get("skip", 0)), {}

    # -- text
    def _text_docs(self, spec, n: int, skip: int) -> list[str]:
        kind = str(spec.kind)
        if kind == "hf_text":
            return _stream_hf_text(spec, n, skip)
        if kind == "dolma_zst":
            return _stream_dolma(spec, n, skip, self.cache_dir)
        raise ValueError(f"{spec.name}: kind {kind} is not a text kind")

    def _text_shard(self, spec, n: int, skip: int, sid_prefix: str):
        from .score import doc_sample

        docs = self._text_docs(spec, n, skip)
        return [x for i, t in enumerate(docs) if (x := doc_sample(t, f"{sid_prefix}:{i}"))]

    # -- chat / pref
    def _chat_shards(self, spec, n: int, skip: dict[str, int], groups: list[str] | None,
                     sid_prefix: str, pref: bool):
        from .score import conv_samples

        counts = group_counts(spec)
        gl = groups if groups is not None else list(counts)
        if self.cap and groups is None:
            gl = gl[: int(self.cap)]
        buckets: dict[str, list] = {g: [] for g in gl}
        dropped: dict[str, int] = {g: 0 for g in gl}
        cols = ([str(spec.get("chosen_col", "chosen")), str(spec.get("rejected_col", "rejected"))]
                if pref else [str(spec.get("messages_col", "messages"))])
        for g, row in iter_parquet_rows(spec, cols, n, skip, gl):
            i = len(buckets[g]) + dropped[g]
            if pref:
                sides = {s: sanitize_messages(row[c]) for s, c in zip(("chosen", "rejected"), cols,
                                                                      strict=True)}
                if any(v is None for v in sides.values()):
                    dropped[g] += 1
                    continue
                for side, msgs in sides.items():
                    for x in conv_samples(self.tok, msgs, f"{sid_prefix}:{slug(g)}:{i}:{side}"):
                        x["side"] = side
                        buckets[g].append(x)
            else:
                msgs = sanitize_messages(row[cols[0]])
                if msgs is None:
                    dropped[g] += 1
                    continue
                buckets[g] += conv_samples(self.tok, msgs, f"{sid_prefix}:{slug(g)}:{i}")
        for g in gl:
            name = slug(g) if spec.get("group_by") else slug(spec.name)
            self.weights[name] = float(counts.get(g, 0))
            self.meta[name] = {"spec": str(spec.name), "group": g, "n_rows": counts.get(g, 0),
                               "n_dropped": dropped[g]}
            yield name, buckets[g]

    # -- public API
    def ref_samples(self) -> dict[str, list]:
        sc = self.cfg.score
        out: dict[str, list] = {"text": [], "chat": []}
        if "text" in self.refs:
            out["text"] = self._text_shard(self.refs.text, int(sc.n_ref_text), 0, "reftext")
        if "chat" in self.refs:
            ref = self.refs.chat
            groups = [str(g) for g in ref.get("groups", [])] or None
            each = int(sc.n_ref_chat) // max(1, len(groups or ["all"]))
            for _, samples in self._chat_shards(ref, each, {}, groups or ["all"], "refchat",
                                                pref=False):
                out["chat"] += samples
        return out

    def iter_shards(self):
        """Yields (shard_id, stage, fmt, samples); shard_id = '<stage>__<dataset>'."""
        per_stage: dict[str, int] = {}
        for spec in self.specs:
            stage = str(spec.stage)
            per_stage[stage] = per_stage.get(stage, 0) + 1
            if self.cap and per_stage[stage] > int(self.cap):
                continue
            kind, n = str(spec.kind), self._n(spec)
            doc_skip, grp_skip = self._ref_skip(spec)
            if kind in ("hf_text", "dolma_zst"):
                name = slug(spec.name)
                self.weights[name] = float(spec.get("weight", 0) or 0)
                self.meta[name] = {"spec": str(spec.name), "kind": kind}
                yield f"{stage}__{name}", stage, "text", self._text_shard(spec, n, doc_skip, name)
            elif kind in ("hf_chat", "hf_pref"):
                for name, samples in self._chat_shards(spec, n, grp_skip, None, slug(spec.name),
                                                       pref=(kind == "hf_pref")):
                    yield f"{stage}__{name}", stage, "chat", samples
            else:
                raise ValueError(f"{spec.name}: unknown kind {kind}")

    def write_weights(self, out_dir: Path) -> None:
        with open(out_dir / "mix_weights.json", "w") as f:
            json.dump({"weights": self.weights, "meta": self.meta}, f, indent=1)
