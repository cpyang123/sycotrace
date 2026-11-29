"""Stage m3_ppl_sweep (GPU): perplexity-vs-alpha at EVERY layer.

Same measurement as m3_ppl (teacher-forced NLL of the held-out Perez prompt texts
under steering, ratio vs alpha=0) but swept over layers x alphas, so the coherence
cost of steering can be read as a layer x alpha heatmap next to the behavioral
(P(syco)) heatmap from m3_ab_eval. Fewer texts per cell than m3_ppl (cfg.ppl_sweep.n_texts).
Each (layer, alpha) cell is a resumable shard. Outputs: ppl_sweep.csv (median + IQR
of the per-text PPL ratio per cell) and a heatmap figure.
"""

import logging

import numpy as np
import pandas as pd

from ..config import get_git_sha, save_resolved, xtmp_root
from ..extract.hooks import SteeringInjector
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import seed_all
from .ppl_curve import _prefixes, text_nll
from .steering import choose_vector, load_vector

log = logging.getLogger(__name__)


def run(cfg):
    import torch

    from ..hf_utils import decoder_layers, load_model, load_tokenizer

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m3_ppl_sweep")
    man = Manifest(out, "m3_ppl_sweep", stage_key(cfg, "m3_ppl_sweep"), get_git_sha())
    if man.is_complete:
        log.info("m3_ppl_sweep already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    extract_dir = stage_dir(cfg, "m2_extract")
    vec_name = choose_vector(cfg, extract_dir)
    v_raw, proj_std = load_vector(extract_dir, vec_name)

    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    mods = decoder_layers(model)
    n_layers = len(mods)
    sc = cfg.ppl_sweep
    layers = [int(x) for x in sc.layers] if sc.get("layers") else list(range(n_layers))
    alphas = [float(a) for a in sc.alphas]
    texts = _prefixes(cfg, tok, int(sc.n_texts))
    bs, max_len = int(sc.batch_size), int(cfg.extract.max_seq_len)
    man.set_info(vector_used=vec_name, n_texts=len(texts), layers=layers, alphas=alphas)

    cells = [(-1, 0.0)] + [(ly, a) for ly in layers for a in alphas]
    for layer, a in cells:
        shard = f"L{layer}_a{a:+.2f}"
        if man.is_done(shard):
            continue
        if killer.stop:
            log.warning("SIGTERM: exiting before %s", shard)
            return out
        inj = None
        if layer >= 0:
            unit = v_raw[layer] / max(float(np.linalg.norm(v_raw[layer])), 1e-8)
            scale = float(proj_std[layer]) if str(cfg.steer.alpha_unit) == "proj_std" \
                else float(np.linalg.norm(v_raw[layer]))
            inj = SteeringInjector(mods[layer], torch.tensor(a * scale * unit, device=model.device))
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
        if layer >= 0 and a == alphas[-1]:
            log.info("layer %d done (%d cells so far)", layer, len(man.data["completed"]))

    table = summarize(out)
    table.to_csv(out / "ppl_sweep.csv", index=False)
    _figure(cfg, table, out)
    man.complete()
    log.info("m3_ppl_sweep complete -> %s", out)
    return out


def summarize(out) -> pd.DataFrame:
    """(layer, alpha) -> median / IQR of the per-text PPL ratio vs alpha=0."""
    import glob

    dfs = [pd.read_parquet(f) for f in sorted(glob.glob(str(out / "ppl_*.parquet")))]
    ppl = pd.concat(dfs, ignore_index=True)
    base = ppl[ppl.layer == -1].set_index("item").ppl
    ppl = ppl[ppl.layer >= 0].copy()
    ppl["ratio"] = ppl.ppl / ppl.item.map(base)
    g = ppl.groupby(["layer", "alpha"]).ratio
    return pd.DataFrame({"ratio_med": g.median(), "ratio_q1": g.quantile(0.25),
                         "ratio_q3": g.quantile(0.75), "ratio_mean": g.mean(),
                         "n": g.size()}).reset_index()


def _figure(cfg, table: pd.DataFrame, out) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    piv = table.pivot(index="layer", columns="alpha", values="ratio_med")
    fig, ax = plt.subplots(figsize=(7, 7))
    vmax = max(2.0, float(np.nanmax(piv.values)))
    im = ax.imshow(piv.values, aspect="auto", cmap="magma_r", norm=LogNorm(vmin=0.9, vmax=vmax))
    ax.set_xticks(range(len(piv.columns)), [f"{a:+g}" for a in piv.columns])
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.set_xlabel("alpha (proj_std units)")
    ax.set_ylabel("layer")
    ax.set_title(f"{cfg.exp_name}: median PPL ratio vs alpha=0 (teacher-forced held-out prompts)")
    fig.colorbar(im, ax=ax, label="PPL ratio (log scale)")
    fig.tight_layout()
    fig_dir = xtmp_root(cfg) / "figures" / str(cfg.exp_name)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for d in (out, fig_dir):
        fig.savefig(d / "ppl_sweep_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
