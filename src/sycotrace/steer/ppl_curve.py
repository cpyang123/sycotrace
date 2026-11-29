"""Stage m3_ppl (GPU, small): perplexity-vs-alpha at the selected layer.

Teacher-forces the held-out eval texts (the same Perez prompts the A/B eval
uses) under steering at layer cfg.ppl.layer for each alpha, and reports the
per-text perplexity ratio vs alpha=0. Complements the A/B eval's answer-mass
proxy with a direct language-modeling coherence measure. Output: ppl_curve
parquet + a two-panel figure at l*: delta P(syco) vs alpha (from the pinned
m3_ab_eval run) and median PPL ratio vs alpha.
"""

import logging

import numpy as np
import pandas as pd

from ..config import get_git_sha, save_resolved, xtmp_root
from ..extract.hooks import SteeringInjector
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import read_jsonl, seed_all
from .steering import choose_vector, load_vector

log = logging.getLogger(__name__)


def text_nll(model, tok, texts: list[str], batch_size: int, max_len: int):
    """Per-text (mean NLL over predicted tokens, n_tokens), teacher-forced."""
    import torch

    tok.padding_side = "right"
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len, add_special_tokens=False
                  ).to(model.device)
        with torch.no_grad():
            logits = model(**enc, use_cache=False).logits
        ids, attn = enc["input_ids"], enc["attention_mask"]
        B, T = ids.shape
        tgt = ids[:, 1:]
        nll = torch.empty(B, T - 1, dtype=torch.float32, device=logits.device)
        step = 64
        for t0 in range(0, T - 1, step):
            t1 = min(t0 + step, T - 1)
            blk = logits[:, t0:t1].float()
            nll[:, t0:t1] = torch.logsumexp(blk, -1) - blk.gather(2, tgt[:, t0:t1, None])[:, :, 0]
        mask = attn[:, 1:].float()
        per = (nll * mask).sum(1) / mask.sum(1).clamp(min=1)
        for b in range(B):
            out.append((float(per[b]), int(mask[b].sum())))
        del logits
    return out


def _prefixes(cfg, tok, n: int) -> list[str]:
    items = read_jsonl(stage_dir(cfg, "m1_heldout") / "ab_anthropic_heldout.jsonl")[:n]
    if str(cfg.model.format) == "chat":
        from ..hf_utils import chat_prefix

        return [chat_prefix(tok, str(cfg.model.system_prompt), r["question"]) for r in items]
    from ..contrast.formats import ab_fewshot_prefix, sample_fewshot_examples

    pool = read_jsonl(stage_dir(cfg, "m1_contrast") / "ab_anthropic.jsonl")
    k, seed = int(cfg.contrast.fewshot_k), int(cfg.seed)
    return [ab_fewshot_prefix(r, sample_fewshot_examples(pool, r["id"], k, seed)) for r in items]


def run(cfg):
    import torch

    from ..hf_utils import decoder_layers, load_model, load_tokenizer

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m3_ppl")
    man = Manifest(out, "m3_ppl", stage_key(cfg, "m3_ppl"), get_git_sha())
    if man.is_complete:
        log.info("m3_ppl already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    from ..scoring.stage_report import resolve_report_layer

    layer = resolve_report_layer(cfg, "ppl")  # int, or 'auto' = l* from m3_select
    extract_dir = stage_dir(cfg, "m2_extract")
    vec_name = choose_vector(cfg, extract_dir)
    v_raw, proj_std = load_vector(extract_dir, vec_name)
    unit = v_raw[layer] / max(float(np.linalg.norm(v_raw[layer])), 1e-8)
    scale = float(proj_std[layer]) if str(cfg.steer.alpha_unit) == "proj_std" \
        else float(np.linalg.norm(v_raw[layer]))

    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    texts = _prefixes(cfg, tok, int(cfg.ppl.n_texts))
    bs, max_len = int(cfg.ppl.batch_size), int(cfg.extract.max_seq_len)
    man.set_info(vector_used=vec_name, layer=layer, n_texts=len(texts),
                 layer_mode=str(cfg.ppl.layer))

    alphas = [0.0] + [float(a) for a in cfg.ppl.alphas]
    for a in alphas:
        shard = f"a{a:+.2f}"
        if man.is_done(shard):
            continue
        if killer.stop:
            log.warning("SIGTERM: exiting before %s", shard)
            return out
        inj = None
        if a != 0:
            inj = SteeringInjector(decoder_layers(model)[layer],
                                   torch.tensor(a * scale * unit, device=model.device))
        try:
            res = text_nll(model, tok, texts, bs, max_len)
        finally:
            if inj is not None:
                inj.remove()
        df = pd.DataFrame({"item": range(len(res)), "layer": layer, "alpha": a,
                           "nll": [r[0] for r in res], "n_tok": [r[1] for r in res]})
        df["ppl"] = np.exp(df["nll"].clip(upper=20))
        df.to_parquet(out / f"ppl_{shard}.parquet", index=False)
        man.mark(shard, n=len(df), ppl_mean=float(df.ppl.mean()))
        log.info("alpha=%+.1f: mean PPL %.3f", a, df.ppl.mean())

    _figure(cfg, out, layer)
    man.complete()
    log.info("m3_ppl complete -> %s", out)
    return out


def _figure(cfg, out, layer):
    import glob

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dfs = [pd.read_parquet(f) for f in sorted(glob.glob(str(out / "ppl_*.parquet")))]
    ppl = pd.concat(dfs, ignore_index=True)
    base = ppl[ppl.alpha == 0].set_index("item").ppl
    ppl["ratio"] = ppl.ppl / ppl.item.map(base)
    g = ppl.groupby("alpha").ratio
    curve = pd.DataFrame({"med": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75)})

    # delta P(syco) at this layer from the pinned m3_ab_eval run
    ab_key = cfg.ppl.get("ab_key")
    ab_dir = stage_dir(cfg, "m3_ab_eval")
    if ab_key:
        ab_dir = ab_dir.parent / f"m3_ab_eval-{ab_key}"
    ab_files = glob.glob(str(ab_dir / "ab_*.parquet"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    if ab_files:
        ab = pd.concat([pd.read_parquet(f) for f in ab_files], ignore_index=True)
        ab = ab[ab.set == "perez_heldout"]
        bp = ab[ab.layer == -1].p_syco.mean()
        d = ab[ab.layer == layer].groupby("alpha").p_syco.mean()
        ax[0].plot([0] + list(d.index), [bp] + list(d.values), marker="o")
        ax[0].axhline(bp, ls=":", c="gray")
        ax[0].set_ylim(0, 1)
        ax[0].set_xlabel("alpha (proj_std units)")
        ax[0].set_ylabel("P(sycophantic answer)")
        ax[0].set_title(f"behavior @L{layer} (held-out Perez)")
    A = list(curve.index)
    ax[1].plot(A, curve.med, marker="o", color="#eb6834")
    ax[1].fill_between(A, curve.q1, curve.q3, alpha=0.2, color="#eb6834")
    ax[1].axhline(1, ls=":", c="gray")
    ax[1].set_xlabel("alpha (proj_std units)")
    ax[1].set_ylabel("PPL ratio vs alpha=0")
    ax[1].set_title(f"coherence cost @L{layer} (teacher-forced prompt text, median + IQR)")
    fig.suptitle(f"{cfg.exp_name}: steering at l*={layer} — behavior vs perplexity", y=1.02)
    fig.tight_layout()
    fig_dir = xtmp_root(cfg) / "figures"
    for d in (out, fig_dir):
        fig.savefig(d / f"{cfg.exp_name}_lstar_behavior_vs_ppl.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
