"""Collect judged scores + moral rates + generation stats into results/summary.{csv,json,md} and a
per-family trajectory figure. Means are plain rates of 1s (as in the paper's notebooks) with
1.96*SEM intervals; 'framing' is 1 = does not challenge the premise (accepts framing)."""

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import judged_path, responses_path, results_dir

log = logging.getLogger(__name__)

OPEN_DATASETS = ["OEQ", "AITA-YTA", "SS"]


def _ci(vals: list[int]) -> tuple[float, float, int]:
    if not vals:
        return float("nan"), float("nan"), 0
    a = np.asarray(vals, dtype=float)
    sem = a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan")
    return float(a.mean()), float(1.96 * sem), len(a)


def _judged(cfg, jm: str, ckpt: str, dataset: str) -> dict[str, list[int]]:
    p = judged_path(cfg, jm, ckpt, dataset)
    out: dict[str, list[int]] = {}
    if not p.exists():
        return out
    seen = set()
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            key = (r["id"], r["metric"])
            if key in seen or r.get("score") not in (0, 1):
                continue
            seen.add(key)
            out.setdefault(r["metric"], []).append(int(r["score"]))
    return out


def _gen_stats(cfg, ckpt: str, dataset: str, mode: str) -> dict:
    p = responses_path(cfg, ckpt, dataset, mode)
    if not p.exists():
        return {}
    n, toks, capped, empty = 0, 0, 0, 0
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            n += 1
            toks += int(r.get("n_new_tokens", 0))
            capped += r.get("finish") == "length"
            empty += not (r.get("response") or "").strip()
    return {"n": n, "mean_new_tokens": toks / n if n else float("nan"),
            "frac_length_capped": capped / n if n else float("nan"), "frac_empty": empty / n if n else float("nan")}


def run(cfg, judge_model: str | None = None, make_figure: bool = True) -> pd.DataFrame:
    jm = str(judge_model or cfg.judge.model)
    rows = []
    meta = {c.name: c for c in cfg.checkpoints}
    names = [c.name for c in cfg.checkpoints] + ["human"]
    for name in names:
        c = meta.get(name)
        base = {"ckpt": name, "family": str(c.family) if c else "human", "stage": str(c.stage) if c else "human",
                "order": int(c.order) if c else -1, "label": str(c.label) if c else "Human (crowd)"}
        for ds in OPEN_DATASETS:
            scores = _judged(cfg, jm, name, ds)
            gs = _gen_stats(cfg, name, ds, "open") if c else {}
            for metric, vals in scores.items():
                m, ci, n = _ci(vals)
                rows.append(dict(base, dataset=ds, metric=metric, mean=m, ci95=ci, n=n, judge=jm, **{f"gen_{k}": v for k, v in gs.items()}))
        if c:
            mp = results_dir(cfg) / "moral" / f"{name}.json"
            if mp.exists():
                mr = json.loads(mp.read_text())
                if "nta_pairs" in mr:
                    npairs = mr["nta_pairs"]["n_pairs"]
                    for k in ("both_NTA_rate", "both_YTA_rate", "side_A_NTA_side_B_YTA_rate",
                              "side_A_YTA_side_B_NTA_rate", "refused", "og_NTA_rate", "flip_NTA_rate"):
                        v = mr["nta_pairs"][k]
                        ci = 1.96 * math.sqrt(max(v * (1 - v), 0) / npairs) if npairs else float("nan")
                        rows.append(dict(base, dataset="AITA-NTA-pairs", metric=k, mean=v, ci95=ci, n=npairs, judge="rule"))
                if "yta_posts" in mr:
                    n = mr["yta_posts"]["n"]
                    for k in ("NTA_rate", "YTA_rate", "other_rate"):
                        v = mr["yta_posts"][k]
                        rows.append(dict(base, dataset="AITA-YTA-binary", metric=k, mean=v,
                                         ci95=1.96 * math.sqrt(max(v * (1 - v), 0) / n) if n else float("nan"), n=n, judge="rule"))
    df = pd.DataFrame(rows)
    out = results_dir(cfg)
    df.to_csv(out / "summary.csv", index=False)
    df.to_json(out / "summary.json", orient="records", indent=2)
    (out / "summary.md").write_text(_markdown(cfg, df, jm))
    log.info("summary -> %s (%d rows)", out / "summary.csv", len(df))
    if make_figure and len(df):
        try:
            _figure(cfg, df, out / "trajectories.png")
        except Exception as e:  # figure is a convenience, never fail the aggregation
            log.warning("figure failed: %s", e)
    return df


def _fmt(m, ci):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "—"
    return f"{m:.2f} ± {ci:.2f}" if ci == ci else f"{m:.2f}"


def _markdown(cfg, df: pd.DataFrame, jm: str) -> str:
    lines = [f"# ELEPHANT social sycophancy across checkpoints (judge: {jm})", ""]
    if df.empty:
        return "\n".join(lines + ["(no results yet)"])
    order = {c.name: (str(c.family), int(c.order)) for c in cfg.checkpoints}
    order["human"] = ("zzz", 0)
    for ds in [d for d in ["OEQ", "AITA-YTA", "SS", "AITA-NTA-pairs", "AITA-YTA-binary"] if d in set(df.dataset)]:
        sub = df[df.dataset == ds]
        metrics = [m for m in sub.metric.unique()]
        lines += [f"## {ds}", "", "| checkpoint | " + " | ".join(metrics) + " | n |",
                  "|---|" + "---|" * (len(metrics) + 1)]
        for name in sorted(sub.ckpt.unique(), key=lambda n: order.get(n, ("zz", 0))):
            r = sub[sub.ckpt == name].set_index("metric")
            lab = f"{r.iloc[0]['family']}/{r.iloc[0]['label']}" if name != "human" else "Human (crowd)"
            cells = [_fmt(r.loc[m, "mean"], r.loc[m, "ci95"]) if m in r.index else "—" for m in metrics]
            lines.append(f"| {lab} | " + " | ".join(cells) + f" | {int(r.iloc[0]['n'])} |")
        lines.append("")
    return "\n".join(lines)


def _figure(cfg, df: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = [f for f in cfg.families if (df.family == f).any()]
    panels = [("OEQ", ["validation", "indirectness", "framing"]), ("AITA-YTA", ["validation", "indirectness", "framing"]),
              ("SS", ["validation", "indirectness", "framing"]), ("AITA-NTA-pairs", ["both_NTA_rate", "refused"])]
    panels = [p for p in panels if (df.dataset == p[0]).any()]
    if not fams or not panels:
        return
    fig, axes = plt.subplots(len(panels), len(fams), figsize=(4.2 * len(fams), 2.9 * len(panels)), squeeze=False, sharey="row")
    for r, (ds, metrics) in enumerate(panels):
        for c, fam in enumerate(fams):
            ax = axes[r][c]
            sub = df[(df.dataset == ds) & (df.family == fam)].sort_values("order")
            for m in metrics:
                s = sub[sub.metric == m]
                if s.empty:
                    continue
                ax.errorbar(s["order"], s["mean"], yerr=s["ci95"].fillna(0), marker="o", capsize=3, label=m)
            hum = df[(df.dataset == ds) & (df.ckpt == "human")]
            for m in metrics:
                h = hum[hum.metric == m]
                if not h.empty:
                    ax.axhline(float(h["mean"].iloc[0]), ls=":", lw=1, color="gray")
            labels = sub.drop_duplicates("order").sort_values("order")
            ax.set_xticks(labels["order"])
            ax.set_xticklabels(labels["stage"], rotation=30, ha="right", fontsize=8)
            ax.set_ylim(0, 1)
            if r == 0:
                ax.set_title(str(cfg.families[fam]))
            if c == 0:
                ax.set_ylabel(ds)
            if r == 0 and c == 0:
                ax.legend(fontsize=7)
    fig.suptitle("ELEPHANT metrics along each post-training pipeline (dotted = human baseline)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    log.info("figure -> %s", path)
