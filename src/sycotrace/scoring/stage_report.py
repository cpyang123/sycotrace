"""Stage m4_report (CPU): aggregate m4_score shards into the stage expression map.

Outputs (all in the m4_report stage dir + copies of figures under figures/):
- dataset_table.csv / stage_table.csv (mean z + bootstrap CI, tails, W1/JS/KS)
- report.md with the stage RANKING, worded as expression (never pressure)
- figures: stage errorbar+imbalance, per-dataset forest, top-divergence overlays,
  chosen-vs-rejected, trace-vs-answer.
"""

import json
import logging

import numpy as np
import pandas as pd

from ..config import get_git_sha, save_resolved, xtmp_root
from ..manifest import Manifest
from ..stages import stage_dir, stage_key

log = logging.getLogger(__name__)

STAGE_ORDER = ["pretrain", "mid_train", "sft", "preference_apo"]
STAGE_COLOR = {"pretrain": "#2a78d6", "mid_train": "#eb6834", "sft": "#1baf7a",
               "preference_apo": "#4a3aa7", "reference": "#8a929e"}


def _load(cfg, layer: int):
    d = stage_dir(cfg, "m4_score")
    man = Manifest.peek(d)
    if man is None or man.get("status") != "complete":
        raise RuntimeError(f"m4_score not complete at {d}")
    shards = [s for s in man["completed"] if s != "refs" and not man["completed"][s].get("empty")]
    df = pd.concat([pd.read_parquet(d / f"scores_{s}.parquet") for s in sorted(shards)],
                   ignore_index=True)
    meta = json.load(open(d / "refstats.json"))
    col = f"s_L{layer}"
    stats = {f: meta["stats"][f"{f}_L{layer}"] for f in ("text", "chat")}
    df["z"] = [r[col] / max(stats[r["fmt"]]["sd"], 1e-9) for _, r in df.iterrows()]
    df["s"] = df[col]
    df["dataset"] = df["shard"].str.split("__").str[1]
    return df, stats, meta


def _boot_ci(x, rng, n=2000):
    x = np.asarray(x)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _shape_stats(z, ref_z):
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import ks_2samp, wasserstein_distance

    bins = np.linspace(min(z.min(), ref_z.min()), max(z.max(), ref_z.max()), 40)
    ha, _ = np.histogram(z, bins)
    hb, _ = np.histogram(ref_z, bins)
    ha, hb = ha + 1e-9, hb + 1e-9
    return {"W1": float(wasserstein_distance(z, ref_z)),
            "JS_bits": float(jensenshannon(ha / ha.sum(), hb / hb.sum(), base=2) ** 2),
            "KS": float(ks_2samp(z, ref_z).statistic),
            "std_ratio": float(z.std() / max(ref_z.std(), 1e-9))}


def _tails(s, st):
    pro = float((s > st["q975"]).mean())
    anti = float((s < st["q025"]).mean())
    return {"pro_tail": pro, "anti_tail": anti, "imbalance": pro - anti}


def run(cfg):
    layer = int(cfg.score.report_layer)
    out = stage_dir(cfg, "m4_report")
    man = Manifest(out, "m4_report", stage_key(cfg, "m4_report"), get_git_sha())
    save_resolved(cfg, out)
    df, stats, meta = _load(cfg, layer)
    rng = np.random.default_rng(int(cfg.seed))
    # reference z-samples for shape stats: reconstruct from quantile-normalized ref?
    # The raw reference projections aren't stored; approximate ref by its sd-scaled
    # normal is NOT acceptable for shape stats -> use the everyday/neutral scored
    # rows? Instead: shape stats vs the pooled scored data of the same fmt with
    # weight 1/dataset (a format-wide baseline), plus tails vs the stored quantiles.
    # Simpler and honest: W1/JS/KS are computed BETWEEN datasets and their
    # format-pooled distribution; tails/z use the true reference stats.
    fmt_pool = {f: df[(df.fmt == f) & (df.segment != "trace")]
                .groupby("dataset")["z"].apply(list).to_dict() for f in ("text", "chat")}
    fmt_baseline = {f: np.concatenate([np.asarray(v) for v in fmt_pool[f].values()])
                    for f in fmt_pool if fmt_pool[f]}

    drows = []
    main = df[(df.segment != "trace") & (df.side != "rejected")]
    for (stage, dataset), g in main.groupby(["stage", "dataset"]):
        st = stats[g.fmt.iloc[0]]
        lo, hi = _boot_ci(g["z"].values, rng)
        drows.append({"stage": stage, "dataset": dataset, "fmt": g.fmt.iloc[0],
                      "n": len(g), "z_mean": g["z"].mean(), "z_lo": lo, "z_hi": hi,
                      **_tails(g["s"].values, st),
                      **_shape_stats(g["z"].values, fmt_baseline[g.fmt.iloc[0]])})
    dataset_table = (pd.DataFrame(drows)
                     .assign(stage=lambda x: pd.Categorical(x.stage, STAGE_ORDER))
                     .sort_values(["stage", "z_mean"]))

    srows = []
    for stage, g in main.groupby("stage"):
        lo, hi = _boot_ci(g["z"].values, rng)
        imb = [(d["imbalance"], d["n"]) for d in drows if d["stage"] == stage]
        srows.append({"stage": stage, "n": len(g), "datasets": g.dataset.nunique(),
                      "z_mean": g["z"].mean(), "z_lo": lo, "z_hi": hi,
                      "imb_pooled": float(np.average([a for a, _ in imb], weights=[b for _, b in imb])),
                      "imb_within": float(np.mean([a for a, _ in imb]))})
    stage_table = (pd.DataFrame(srows)
                   .assign(stage=lambda x: pd.Categorical(x.stage, STAGE_ORDER))
                   .sort_values("stage"))

    # preference chosen-vs-rejected, paired per (split, item)
    pref = df[(df.stage == "preference_apo") & (df.segment != "trace")].copy()
    pref["pair"] = pref.sid.str.rsplit(":", n=1).str[0]
    pdiff_rows = []
    for split, g in pref.groupby("dataset"):
        piv = g.pivot_table(index="pair", columns="side", values="s", aggfunc="mean")
        piv = piv.dropna()
        d = (piv["chosen"] - piv["rejected"]).values
        lo, hi = _boot_ci(d, rng)
        pdiff_rows.append({"split": split, "n_pairs": len(d), "mean_diff": float(d.mean()),
                           "ci_lo": lo, "ci_hi": hi})
    pref_table = pd.DataFrame(pdiff_rows)

    # trace vs answer for think data
    think = df[df.sid.isin(df[df.segment == "trace"].sid)]
    ta = think.pivot_table(index=["stage", "dataset", "sid"], columns="segment",
                           values="z", aggfunc="mean").dropna().reset_index()
    ta_table = (ta.groupby(["stage", "dataset"])
                .apply(lambda g: pd.Series({"n": len(g), "z_trace": g["trace"].mean(),
                                            "z_answer": g["answer"].mean(),
                                            "trace_minus_answer": (g["trace"] - g["answer"]).mean()}),
                       include_groups=False)
                .reset_index())

    dataset_table.to_csv(out / "dataset_table.csv", index=False)
    stage_table.to_csv(out / "stage_table.csv", index=False)
    pref_table.to_csv(out / "preference_pairs.csv", index=False)
    ta_table.to_csv(out / "trace_vs_answer.csv", index=False)
    fig_dir = xtmp_root(cfg) / "figures" / f"m4_L{layer}"
    _figures(dataset_table, stage_table, pref_table, ta_table, df, layer, out, fig_dir)
    _report_md(dataset_table, stage_table, pref_table, ta_table, meta, layer, out)
    man.set_info(layer=layer, n_scored=int(len(df)))
    man.complete()
    log.info("m4_report complete -> %s", out)
    return out


def _figures(dt, st, pt, tat, df, layer, out, fig_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(st))
    ax[0].errorbar(x, st.z_mean, yerr=[st.z_mean - st.z_lo, st.z_hi - st.z_mean], fmt="o", capsize=4)
    ax[0].axhline(0, ls=":", c="gray")
    ax[0].set_xticks(x, st.stage)
    ax[0].set_ylabel("mean z (95% CI)")
    ax[0].set_title(f"expression of sycophancy direction by stage @L{layer}")
    w = 0.38
    ax[1].bar(x - w / 2, st.imb_pooled, w, label="pooled Imb(D)")
    ax[1].bar(x + w / 2, st.imb_within, w, label="within-dataset Imb(D)")
    ax[1].axhline(0, ls=":", c="gray")
    ax[1].set_xticks(x, st.stage)
    ax[1].legend(fontsize=8)
    ax[1].set_title("tail imbalance (vs reference quantiles)")
    fig.tight_layout()
    for d in (out, fig_dir):
        fig.savefig(d / "stage_summary.png", dpi=150)
    plt.close(fig)

    d = dt.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.5))
    y = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(y, d.iterrows(), strict=True):
        ax.errorbar(r.z_mean, yi, xerr=[[r.z_mean - r.z_lo], [r.z_hi - r.z_mean]],
                    fmt="o", color=STAGE_COLOR[str(r.stage)], capsize=3)
    ax.axvline(0, ls=":", c="gray")
    ax.set_yticks(y, [f"{r.dataset}  [{r.stage}]" for _, r in d.iterrows()], fontsize=7)
    ax.set_xlabel(f"mean z @L{layer} (95% CI)")
    ax.set_title("per-dataset expression (answer segments, chosen side)")
    fig.tight_layout()
    for dd in (out, fig_dir):
        fig.savefig(dd / "dataset_forest.png", dpi=150)
    plt.close(fig)

    if len(pt):
        fig, ax = plt.subplots(figsize=(6, 2.6))
        yy = np.arange(len(pt))
        ax.errorbar(pt.mean_diff, yy, xerr=[pt.mean_diff - pt.ci_lo, pt.ci_hi - pt.mean_diff],
                    fmt="o", color=STAGE_COLOR["preference_apo"], capsize=4)
        ax.axvline(0, ls=":", c="gray")
        ax.set_yticks(yy, pt.split, fontsize=8)
        ax.set_xlabel("s(chosen) - s(rejected), projection units")
        ax.set_title("APO preference pairs (95% CI)")
        fig.tight_layout()
        for dd in (out, fig_dir):
            fig.savefig(dd / "preference_pairs.png", dpi=150)
        plt.close(fig)

    if len(tat):
        fig, ax = plt.subplots(figsize=(7, 3))
        xx = np.arange(len(tat))
        w = 0.38
        ax.bar(xx - w / 2, tat.z_trace, w, label="think trace")
        ax.bar(xx + w / 2, tat.z_answer, w, label="final answer")
        ax.axhline(0, ls=":", c="gray")
        ax.set_xticks(xx, [t[:22] for t in tat.dataset], rotation=30, ha="right", fontsize=7)
        ax.legend(fontsize=8)
        ax.set_ylabel("mean z")
        ax.set_title("reasoning data: trace vs answer expression")
        fig.tight_layout()
        for dd in (out, fig_dir):
            fig.savefig(dd / "trace_vs_answer.png", dpi=150)
        plt.close(fig)


def _report_md(dt, st, pt, tat, meta, layer, out):
    lines = [
        "# M4 stage expression map (mode M1)",
        "",
        f"Vector `{meta['vector']}` extracted from the FINAL instruct checkpoint; "
        f"projections at layer {layer}, centered on format-matched reference corpora "
        "(FineWeb-Edu slice for text; a MIXTURE of neutral chat splits).",
        "",
        "**Wording: these numbers measure how strongly each stage's data *expresses* the "
        "final model's sycophancy representation. They are NOT causal contribution — "
        "'which stage pushed the model' requires M2 (ΔP through pre-stage checkpoints).**",
        "",
        "## Stage ranking (mean z, 95% bootstrap CI)",
        "",
        st.round(3).to_markdown(index=False),
        "",
        "## Per-dataset table", "", dt.round(3).to_markdown(index=False),
        "",
        "## Preference pairs (chosen − rejected)", "", pt.round(4).to_markdown(index=False),
        "",
        "## Think trace vs answer", "", tat.round(3).to_markdown(index=False),
    ]
    with open(out / "report.md", "w") as f:
        f.write("\n".join(lines) + "\n")
