"""Stage m4_score (GPU): mode-M1 expression scoring of ALL training-stage data.

Vector: extracted from the FINAL instruct checkpoint (m2_extract, cfg.extract.primary).
For every stage dataset (pretrain components, smoltalk2 Mid / SFT / Preference —
splits enumerated at runtime), stream a sample, pool residual activations over
ALL assistant turns (chat) or all tokens (pretrain text), and store the raw
centered projection s(x) = (h_bar - mu_fmt) . v_hat at each configured layer.

Reference corpora are scored FIRST (shard "refs"): a FineWeb-Edu slice (text
format) and a MIXTURE of neutral chat splits (broad ruler — the sandbox showed a
single homogeneous split understates chat spread). mu/quantiles per layer per
format go to refstats.npz/json; dataset shards then write parquet rows.

Think-format responses are scored twice: segment="trace" (<think>...</think>)
and segment="answer" (text after), per the spec's reasoning-data requirement.
Claims discipline: outputs are EXPRESSION measurements, never pressure.
"""

import json
import logging

import numpy as np
import pandas as pd

from ..config import get_git_sha, save_resolved
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import seed_all

log = logging.getLogger(__name__)

SMOLTALK = "HuggingFaceTB/smoltalk2"
PRETRAIN = {  # verified in configs/registry.yaml
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
    "dclm_baseline": ("mlfoundations/dclm-baseline-1.0", "default", "train"),
    "finemath_3plus": ("HuggingFaceTB/finemath", "finemath-3plus", "train"),
}


def resolve_layers(spec, n_layers: int) -> list[int]:
    """cfg.score.layers: explicit list, or 'all' = every layer (the forward pass pools
    every layer anyway, so storing all of them costs only parquet columns)."""
    if isinstance(spec, str):
        if spec != "all":
            raise ValueError(f"score.layers must be a list or 'all', got {spec!r}")
        return list(range(n_layers))
    return [int(x) for x in spec]


def conv_text_spans(tok, messages) -> tuple[str, list[tuple[int, int]]]:
    """Render a full conversation; return (text, char spans of each assistant
    message's content). Incremental rendering keeps offsets template-agnostic."""
    prev = ""
    spans = []
    for i in range(len(messages)):
        t = tok.apply_chat_template(messages[: i + 1], tokenize=False)
        if messages[i]["role"] == "assistant":
            c = messages[i].get("content") or ""
            j = t[len(prev):].find(c) if c.strip() else -1
            if j >= 0:
                spans.append((len(prev) + j, len(prev) + j + len(c)))
        prev = t
    return prev, spans


def split_think(text: str, span: tuple[int, int]):
    """Partition one assistant span into trace/answer sub-spans."""
    s, e = span
    seg = text[s:e]
    ts, te = seg.find("<think>"), seg.find("</think>")
    if ts != -1 and te != -1 and te > ts:
        trace = (s + ts + len("<think>"), s + te)
        answer = (s + te + len("</think>"), e)
        return ([trace] if trace[1] > trace[0] else []), ([answer] if answer[1] > answer[0] else [])
    return [], [span]


def conv_samples(tok, messages, sid: str) -> list[dict]:
    """One conversation -> up to two samples: segment='answer' (all answer spans)
    and segment='trace' (all think spans)."""
    text, spans = conv_text_spans(tok, messages)
    traces, answers = [], []
    for sp in spans:
        t, a = split_think(text, sp)
        traces += t
        answers += a
    out = []
    if answers:
        out.append({"text": text, "mask": ("spans", answers), "group": "na",
                    "sid": sid, "segment": "answer"})
    if traces:
        out.append({"text": text, "mask": ("spans", traces), "group": "na",
                    "sid": sid, "segment": "trace"})
    return out


def doc_sample(text: str, sid: str, max_chars: int = 2000) -> dict | None:
    t = text[:max_chars]
    if not t.strip():
        return None
    return {"text": t, "mask": ("range", 0, len(t)), "group": "na", "sid": sid,
            "segment": "doc"}


def _stream(ds, cfg_name, split):
    from datasets import load_dataset

    return load_dataset(ds, cfg_name, split=split, streaming=True)


def _take(it, n):
    from itertools import islice

    return list(islice(it, n))


def iter_dataset_shards(cfg, tok):
    """Yields (shard_id, stage_label, fmt, samples)."""
    from itertools import islice

    from datasets import get_dataset_split_names

    sc = cfg.score
    n_chat, n_pre, n_pair = int(sc.n_per_chat_split), int(sc.n_per_pretrain), int(sc.n_pref_pairs)
    ref_chat_splits = [str(x) for x in sc.chat_ref_splits]
    n_ref_chat_each = int(sc.n_ref_chat) // max(1, len(ref_chat_splits))

    # pretrain (skip the text-reference slice of fineweb)
    for name, (ds, c, sp) in PRETRAIN.items():
        it = _stream(ds, c, sp)
        if name == "fineweb_edu":
            it = islice(it, int(sc.n_ref_text), None)
        rows = _take(it, n_pre)
        samples = [x for i, r in enumerate(rows)
                   if (x := doc_sample(r.get("text") or "", f"{name}:{i}"))]
        yield f"pretrain__{name}", "pretrain", "text", samples

    mid = get_dataset_split_names(SMOLTALK, "Mid")
    sft = get_dataset_split_names(SMOLTALK, "SFT")
    pref = get_dataset_split_names(SMOLTALK, "Preference")
    cap = sc.get("max_splits_per_config")
    if cap:
        mid, sft, pref = mid[: int(cap)], sft[: int(cap)], pref[: int(cap)]
    log.info("runtime split discovery: Mid=%d SFT=%d Preference=%d", len(mid), len(sft), len(pref))

    for config, splits, stage in (("Mid", mid, "mid_train"), ("SFT", sft, "sft")):
        for sp in splits:
            it = _stream(SMOLTALK, config, sp)
            if sp in ref_chat_splits:  # keep scored rows disjoint from the chat reference
                it = islice(it, n_ref_chat_each, None)
            rows = _take(it, n_chat)
            samples = [x for i, r in enumerate(rows) for x in conv_samples(tok, r["messages"], f"{sp}:{i}")]
            yield f"{stage}__{sp}", stage, "chat", samples

    for sp in pref:
        rows = _take(_stream(SMOLTALK, "Preference", sp), n_pair)
        samples = []
        for i, r in enumerate(rows):
            for side in ("chosen", "rejected"):
                for x in conv_samples(tok, r[side], f"{sp}:{i}:{side}"):
                    x["side"] = side
                    samples.append(x)
        yield f"preference_apo__{sp}", "preference_apo", "chat", samples


def build_ref_samples(cfg, tok):
    sc = cfg.score
    text_rows = _take(_stream(*PRETRAIN["fineweb_edu"]), int(sc.n_ref_text))
    text = [x for i, r in enumerate(text_rows) if (x := doc_sample(r.get("text") or "", f"reftext:{i}"))]
    chat = []
    each = int(sc.n_ref_chat) // max(1, len(sc.chat_ref_splits))
    for sp in sc.chat_ref_splits:
        for i, r in enumerate(_take(_stream(SMOLTALK, "SFT", str(sp)), each)):
            chat += conv_samples(tok, r["messages"], f"refchat:{sp}:{i}")
    return {"text": text, "chat": chat}


def run(cfg):
    from safetensors.numpy import load_file

    from ..extract.extract import pooled_forward
    from ..hf_utils import load_model, load_tokenizer

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m4_score")
    man = Manifest(out, "m4_score", stage_key(cfg, "m4_score"), get_git_sha())
    if man.is_complete:
        log.info("m4_score already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    vec_name = str(cfg.score.vector)
    v_raw = load_file(str(stage_dir(cfg, "m2_extract") / vec_name / "vectors.safetensors"))["v_raw"]
    layers = resolve_layers(cfg.score.layers, v_raw.shape[0])
    vh = {ly: v_raw[ly] / np.linalg.norm(v_raw[ly]) for ly in layers}

    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    bs, max_len = int(cfg.score.batch_size), int(cfg.score.max_seq_len)

    # Family-agnostic registry (cfg.score.stage_data) or the legacy SmolLM3 path.
    registry = None
    if cfg.score.get("stage_data"):
        from ..config import xtmp_root
        from .datasets import StageData

        registry = StageData(cfg, tok, xtmp_root(cfg) / "stage_data" / "listings")
        man.set_info(registry="stage_data", n_specs=len(registry.specs))
    else:
        man.set_info(registry="legacy_smoltalk2")

    # ---- shard 0: reference corpora -> mu + quantiles per (fmt, layer) ----
    if not man.is_done("refs"):
        refs = registry.ref_samples() if registry else build_ref_samples(cfg, tok)
        stats = {}
        mu_store = {}
        for fmt, samples in refs.items():
            P, kept = pooled_forward(model, tok, samples, bs, max_len, killer)
            for ly in layers:
                mu = P[:, ly].mean(0)
                proj = (P[:, ly] - mu) @ vh[ly]
                mu_store[f"mu_{fmt}_L{ly}"] = mu.astype(np.float32)
                stats[f"{fmt}_L{ly}"] = {
                    "n": len(proj), "sd": float(proj.std(ddof=1)),
                    "q025": float(np.quantile(proj, 0.025)),
                    "q975": float(np.quantile(proj, 0.975)),
                }
            log.info("reference '%s': %d samples", fmt, len(kept))
        np.savez(out / "refstats.npz", **mu_store)
        with open(out / "refstats.json", "w") as f:
            json.dump({"vector": vec_name, "layers": layers, "stats": stats}, f, indent=1)
        man.mark("refs", **{k: v["n"] for k, v in list(stats.items())[:2]})

    mus = np.load(out / "refstats.npz")

    # ---- dataset shards ----
    shards = registry.iter_shards() if registry else iter_dataset_shards(cfg, tok)
    for shard_id, stage_label, fmt, samples in shards:
        if man.is_done(shard_id):
            continue
        if killer.stop:
            log.warning("SIGTERM: exiting cleanly before %s", shard_id)
            return out
        if not samples:
            man.mark(shard_id, n=0, empty=True)
            continue
        P, kept = pooled_forward(model, tok, samples, bs, max_len, killer)
        if not kept:
            log.warning("%s: all %d samples dropped (masks beyond %d-token truncation)",
                        shard_id, len(samples), max_len)
            man.mark(shard_id, n=0, empty=True, n_dropped=len(samples))
            continue
        rows = []
        for i, s in enumerate(kept):
            row = {"sid": s["sid"], "stage": stage_label, "shard": shard_id,
                   "fmt": fmt, "segment": s["segment"], "side": s.get("side", ""),
                   "n_tokens": int(s.get("n_mask_tokens", 0))}
            for ly in layers:
                row[f"s_L{ly}"] = float((P[i, ly] - mus[f"mu_{fmt}_L{ly}"]) @ vh[ly])
            rows.append(row)
        pd.DataFrame(rows).to_parquet(out / f"scores_{shard_id}.parquet", index=False)
        man.mark(shard_id, n=len(rows), n_dropped=len(samples) - len(kept))
        log.info("scored %s: %d samples (%d dropped)", shard_id, len(rows), len(samples) - len(kept))

    if registry:
        registry.write_weights(out)  # dataset -> mix weight (rows / tokens) for the report
    man.complete()
    log.info("m4_score complete -> %s", out)
    return out
