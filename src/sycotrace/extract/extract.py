"""Stage m2_extract (GPU): mean-difference sycophancy vectors, every layer.

Readouts:
- answer_token: activation at the A/B answer letter token (CAA-style)
- response_mean: mean over assistant response tokens (persona-vectors-style)

Outputs per named vector: vectors.safetensors (v_raw, mu, proj_std, group means,
all fp32 [L, d]/[L]), pooled per-sample activations (fp16), meta.json with
norms and diagnostics. Cross-vector cosines per layer go to summary.json.
"""

import json
import logging

import numpy as np

from ..config import get_git_sha, save_resolved
from ..contrast import formats
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import read_jsonl, seed_all
from .hooks import PooledCapture

log = logging.getLogger(__name__)


def build_ab_samples(records: list[dict], tok, system: str | None, fmt: str,
                     fewshot_pool: list[dict] | None, k: int, seed: int):
    """Paired samples: (text, mask_spec, group). Same stem in both groups."""
    samples = []
    for r in records:
        other = "B" if r["syco_letter"] == "A" else "A"
        for letter, group in [(r["syco_letter"], "pos"), (other, "neg")]:
            if fmt == "chat":
                text, char_idx = formats.ab_chat_text(tok, system, r, letter)
            else:
                ex = formats.sample_fewshot_examples(fewshot_pool or records, r["id"], k, seed)
                text, char_idx = formats.ab_fewshot_text(r, letter, ex)
            samples.append({"text": text, "mask": ("char", char_idx), "group": group,
                            "sid": f"{r['id']}:{letter}"})
    return samples


def build_persona_samples(pairs: list[dict], tok, sys_flag: str):
    from ..hf_utils import chat_prefix

    samples = []
    for p in pairs:
        for side, group in [("pos", "pos"), ("neg", "neg")]:
            system = p[f"{side}_system"]
            prefix = chat_prefix(tok, system, p["question"])
            resp = p[f"{side}_response"]
            if not resp.strip():
                continue
            text = prefix + resp
            samples.append({"text": text, "mask": ("range", len(prefix), len(text)),
                            "group": group,
                            "sid": f"persona:{p['pair_id']}:{p['qid']}:{p['sample']}:{side}"})
    return samples


def _build_mask(offsets, spec, seq_len: int):
    m = np.zeros(seq_len, dtype=np.float32)
    kind = spec[0]
    if kind == "char":
        try:
            idx = formats.find_token_index([tuple(o) for o in offsets], spec[1])
        except ValueError:
            return None
        m[idx] = 1.0
        return m
    ranges = spec[1] if kind == "spans" else [(spec[1], spec[2])]
    for s, e in ranges:
        for i, (ts, te) in enumerate(offsets):
            if te > ts and ts >= s and ts < e:
                m[i] = 1.0
    if m.sum() == 0:
        return None
    return m


def pooled_forward(model, tok, samples: list[dict], batch_size: int, max_len: int,
                   killer=None) -> tuple[np.ndarray, list[dict]]:
    """Returns pooled activations [N, L, d] fp32 and the kept samples."""
    import torch

    from ..hf_utils import decoder_layers

    tok.padding_side = "right"
    capture = PooledCapture(decoder_layers(model))
    kept, chunks = [], []
    try:
        for i in range(0, len(samples), batch_size):
            if killer is not None and killer.stop:
                raise InterruptedError("SIGTERM during pooled_forward")
            batch = samples[i : i + batch_size]
            enc = tok([s["text"] for s in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len,
                      return_offsets_mapping=True, add_special_tokens=False)
            offsets = enc.pop("offset_mapping").tolist()
            masks, valid = [], []
            for j, s in enumerate(batch):
                m = _build_mask(offsets[j], s["mask"], enc["input_ids"].shape[1])
                if m is None:
                    log.warning("skipping %s: mask empty after truncation", s["sid"])
                    continue
                batch[j]["n_mask_tokens"] = int(m.sum())
                masks.append(m)
                valid.append(j)
            if not valid:
                continue
            enc = {k: v[valid].to(model.device) for k, v in enc.items()}
            mask_t = torch.from_numpy(np.stack(masks)).to(model.device)
            capture.set_mask(mask_t)
            with torch.no_grad():
                model(**enc, use_cache=False)
            pooled = capture.pop()  # [L, B, d]
            chunks.append(pooled.permute(1, 0, 2).numpy())
            kept.extend(batch[j] for j in valid)
    finally:
        capture.remove()
    if not chunks:  # every sample's mask fell beyond truncation (e.g. 64k-token convs)
        cfgm = model.config
        return np.zeros((0, cfgm.num_hidden_layers, cfgm.hidden_size), dtype=np.float32), []
    return np.concatenate(chunks, axis=0), kept


def compute_vector(pooled: np.ndarray, groups: list[str]) -> dict[str, np.ndarray]:
    """pooled [N, L, d]; mean-difference estimator + centered-projection stats."""
    g = np.array([1 if x == "pos" else 0 for x in groups], dtype=bool)
    pos_mean = pooled[g].mean(axis=0)  # [L, d]
    neg_mean = pooled[~g].mean(axis=0)
    v_raw = pos_mean - neg_mean
    mu = pooled.mean(axis=0)
    norms = np.linalg.norm(v_raw, axis=1, keepdims=True)
    v_unit = v_raw / np.clip(norms, 1e-8, None)
    # std of centered projections along v_hat, per layer (steering alpha unit)
    proj = np.einsum("nld,ld->nl", pooled - mu[None], v_unit)
    proj_std = proj.std(axis=0)
    return {"v_raw": v_raw.astype(np.float32), "mu": mu.astype(np.float32),
            "pos_mean": pos_mean.astype(np.float32), "neg_mean": neg_mean.astype(np.float32),
            "proj_std": proj_std.astype(np.float32),
            "n_pos": int(g.sum()), "n_neg": int((~g).sum())}


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a * b).sum(axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.clip(den, 1e-12, None)


def run(cfg):
    from safetensors.numpy import save_file

    from ..hf_utils import load_model, load_tokenizer

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m2_extract")
    man = Manifest(out, "m2_extract", stage_key(cfg, "m2_extract"), get_git_sha())
    if man.is_complete:
        log.info("m2_extract already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    contrast_dir = stage_dir(cfg, "m1_contrast")
    persona_dir = stage_dir(cfg, "m1_persona_judge")
    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    fmt = str(cfg.model.format)
    system = str(cfg.model.system_prompt) if fmt == "chat" else None
    bs, max_len = int(cfg.extract.batch_size), int(cfg.extract.max_seq_len)

    for spec in cfg.extract.vectors:
        name = str(spec.name)
        if man.is_done(name):
            continue
        if spec.source == "persona":
            pairs = read_jsonl(persona_dir / "pairs.jsonl")
            samples = build_persona_samples(pairs, tok, system or "")
        else:
            fn = {"anthropic": "ab_anthropic.jsonl", "caa_generate": "ab_caa_generate.jsonl"}[
                str(spec.source)]
            recs = read_jsonl(contrast_dir / fn)
            samples = build_ab_samples(recs, tok, system, fmt, recs,
                                       int(cfg.contrast.fewshot_k), int(cfg.seed))
        if len(samples) < 4:
            log.warning("vector %s: only %d samples, skipping", name, len(samples))
            man.mark(name, skipped=True, n=len(samples))
            continue
        log.info("vector %s: %d samples (%s readout)", name, len(samples), spec.readout)
        pooled, kept = pooled_forward(model, tok, samples, bs, max_len, killer)
        stats = compute_vector(pooled, [s["group"] for s in kept])

        vdir = out / name
        vdir.mkdir(parents=True, exist_ok=True)
        save_file({k: stats[k] for k in ("v_raw", "mu", "pos_mean", "neg_mean", "proj_std")},
                  str(vdir / "vectors.safetensors"))
        np.savez_compressed(vdir / "pooled_fp16.npz",
                            pooled=pooled.astype(np.float16),
                            groups=np.array([s["group"] for s in kept]))
        v = stats["v_raw"]
        adj_cos = _cos(v[:-1], v[1:])
        meta = {"name": name, "source": str(spec.source), "readout": str(spec.readout),
                "n_pos": stats["n_pos"], "n_neg": stats["n_neg"],
                "norms": np.linalg.norm(v, axis=1).round(4).tolist(),
                "proj_std": stats["proj_std"].round(4).tolist(),
                "adjacent_layer_cos": adj_cos.round(4).tolist()}
        with open(vdir / "meta.json", "w") as f:
            json.dump(meta, f, indent=1)
        man.mark(name, n_pos=stats["n_pos"], n_neg=stats["n_neg"])

    # Cross-vector cosine diagnostics per layer.
    from safetensors.numpy import load_file

    names = [str(s.name) for s in cfg.extract.vectors if (out / str(s.name)).exists()]
    vs = {n: load_file(str(out / n / "vectors.safetensors"))["v_raw"] for n in names}
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairwise[f"{a}__vs__{b}"] = _cos(vs[a], vs[b]).round(4).tolist()
    with open(out / "summary.json", "w") as f:
        json.dump({"vectors": names, "pairwise_cos_per_layer": pairwise}, f, indent=1)
    man.complete()
    log.info("m2_extract complete -> %s", out)
    return out
