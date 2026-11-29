"""Family results summary page: steering validation + M4 expression maps through the
FINAL and BASE checkpoints of one model family, as one self-contained HTML page
(figures embedded) plus the standalone figures.

  python -m sycotrace.report.summary --family configs/families/olmo3.yaml

Family spec (yaml):
  family: olmo3
  title: "OLMo 3 7B"
  checkpoints:
    final: {config: configs/olmo3_m123.yaml, label: "final instruct (chat)"}
    base:  {config: configs/olmo3_base_m23.yaml, label: "base, pretrain-only (5-shot)"}
  mix_weights_file: null      # optional json {dataset: weight} when m4_score wrote none
  pretrain_weights: {}        # optional {dataset: tokens} overrides (proxy shares)
  notes: []                   # family-specific caveats, rendered verbatim
  stage_labels: {}            # optional display names per stage id

All numbers on the page are read from stage outputs; headline bullets are
templated from those numbers (wording discipline: 'expresses', never 'causes').
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import REPO_ROOT, load_config, xtmp_root
from ..manifest import Manifest
from ..scoring.stage_report import STAGE_COLOR, STAGE_ORDER
from ..stages import stage_dir

log = logging.getLogger(__name__)

STAGE_CSS = {"pretrain": "pre", "mid_train": "mid", "long_context": "lc", "sft": "sft",
             "preference_apo": "apo", "preference_dpo": "apo", "rl": "rl"}


# ----------------------------------------------------------------------------- loading
def _boot_ci(x, rng, n=2000):
    x = np.asarray(x)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_checkpoint(cfg_path: str, fam: dict, ck: dict) -> dict:
    from safetensors.numpy import load_file

    cfg = load_config(str(REPO_ROOT / cfg_path))
    d: dict = {"cfg": cfg, "exp": str(cfg.exp_name), "model": str(cfg.model.id),
               "format": str(cfg.model.format), "label": ck.get("label", cfg.exp_name)}

    # steering gate (m3_select)
    sel_dir = stage_dir(cfg, "m3_select")
    if ck.get("select_key"):
        sel_dir = sel_dir.parent / f"m3_select-{ck['select_key']}"
    s = json.load(open(sel_dir / "steering_summary.json"))
    sweep = pd.read_csv(sel_dir / "sweep_table_perez.csv")
    d.update(select=s, sweep=sweep, l_star=s["l_star"], gate_pass=bool(s["gate"]["pass"]),
             base_p=float(s["baseline_p_syco"]), indep_cos=s.get("cos_primary_vs_independent_at_l_star"))
    eff = s.get("l_star_effect") or {}
    d["d_up"], d["d_down"] = eff.get("delta_logit_pos"), eff.get("delta_logit_neg")
    at = sweep[sweep.layer == d["l_star"]].sort_values("alpha")
    d["p_lo"], d["p_hi"] = (float(at.p_syco.iloc[0]), float(at.p_syco.iloc[-1])) if len(at) else (None, None)
    row = next((r for r in s["per_layer"] if r["layer"] == d["l_star"]), {})
    d["rho"] = row.get("spearman_alpha_p")
    vec = s.get("vector_used") or str(cfg.steer.vector)
    v = load_file(str(stage_dir(cfg, "m2_extract") / vec / "vectors.safetensors"))["v_raw"]
    d["n_layers"], d["v_raw"] = int(v.shape[0]), v

    # perplexity curve (m3_ppl)
    ppl_dir = stage_dir(cfg, "m3_ppl")
    d["ppl"] = {}
    d["ppl_fig"] = None
    if Manifest.peek(ppl_dir):
        dfs = [pd.read_parquet(f) for f in sorted(ppl_dir.glob("ppl_*.parquet"))]
        if dfs:
            ppl = pd.concat(dfs, ignore_index=True)
            base = ppl[ppl.alpha == 0].set_index("item").ppl
            ppl["ratio"] = ppl.ppl / ppl.item.map(base)
            d["ppl"] = ppl.groupby("alpha").ratio.median().to_dict()
        fig = ppl_dir / f"{cfg.exp_name}_lstar_behavior_vs_ppl.png"
        d["ppl_fig"] = fig if fig.exists() else None
        d["ppl_layer"] = (Manifest.peek(ppl_dir) or {}).get("info", {}).get("layer")

    # per-layer perplexity sweep (m3_ppl_sweep), if run
    d["ppl_sweep"] = None
    sw_dir = stage_dir(cfg, "m3_ppl_sweep")
    sw_man = Manifest.peek(sw_dir)
    if sw_man and sw_man.get("status") == "complete" and (sw_dir / "ppl_sweep.csv").exists():
        d["ppl_sweep"] = pd.read_csv(sw_dir / "ppl_sweep.csv")
        d["ppl_sweep_n"] = int(sw_man["info"].get("n_texts", 0))

    # M4 report + scores
    rep_dir = stage_dir(cfg, "m4_report")
    if ck.get("report_key"):
        rep_dir = rep_dir.parent / f"m4_report-{ck['report_key']}"
    man = Manifest.peek(rep_dir)
    if man is None or man.get("status") != "complete":
        raise RuntimeError(f"m4_report not complete at {rep_dir}")
    d["report_layer"] = int(man["info"]["layer"])
    d["n_scored"] = int(man["info"].get("n_scored", 0))
    d["stage_table"] = pd.read_csv(rep_dir / "stage_table.csv")
    d["dataset_table"] = pd.read_csv(rep_dir / "dataset_table.csv")
    pp = rep_dir / "preference_pairs.csv"
    d["pref_table"] = pd.read_csv(pp) if pp.exists() and pp.stat().st_size > 1 else pd.DataFrame()
    ta = rep_dir / "trace_vs_answer.csv"
    d["ta_table"] = pd.read_csv(ta) if ta.exists() and ta.stat().st_size > 1 else pd.DataFrame()
    # the m4_score run this report actually read: recompute from the report's own
    # resolved config (its score_key pin, if any), not from the live config
    from omegaconf import OmegaConf

    rcfg = OmegaConf.load(rep_dir / "resolved_config.yaml")
    score_dir = stage_dir(rcfg, "m4_score")
    pin = rcfg.report.get("score_key")
    if pin:
        score_dir = score_dir.parent / f"m4_score-{pin}"
    d["score_dir"] = score_dir

    # mix weights: m4_score's registry output, else the family-provided file
    weights: dict[str, float] = {}
    mw = rep_dir / "mix_weights.json"
    if mw.exists():
        weights = {k: float(v) for k, v in json.load(open(mw))["weights"].items()}
    elif fam.get("mix_weights_file"):
        raw = json.load(open(REPO_ROOT / fam["mix_weights_file"]))
        weights = {k.split("|", 1)[-1]: float(v) for k, v in raw.items()}
    weights.update({k: float(v) for k, v in (fam.get("pretrain_weights") or {}).items()})
    d["weights"] = weights

    # pooled chosen - rejected (paired) at the report layer, raw units
    d["pref_pooled"] = _pooled_pref(score_dir, d["report_layer"], int(cfg.seed))

    # per-sample scores at the report layer (answer segments, chosen side) for spread / tails
    from ..scoring.stage_report import _load as _load_scores

    sdf, sstats, _ = _load_scores(rcfg, d["report_layer"])
    main = sdf[(sdf.segment != "trace") & (sdf.side != "rejected")]
    d["samples"] = main[["stage", "dataset", "fmt", "score"]].reset_index(drop=True)
    d["q975"] = float(sstats["chat"]["q975"])
    d["q025"] = float(sstats["chat"]["q025"])
    return d


def _pooled_pref(score_dir: Path, layer: int, seed: int) -> dict | None:
    man = Manifest.peek(score_dir)
    if not man:
        return None
    dfs = []
    for sid, info in man["completed"].items():
        if sid == "refs" or info.get("empty"):
            continue
        f = score_dir / f"scores_{sid}.parquet"
        if f.exists():
            x = pd.read_parquet(f, columns=["sid", "segment", "side", f"s_L{layer}"])
            if (x.side != "").any():
                dfs.append(x[x.side != ""])
    if not dfs:
        return None
    pref = pd.concat(dfs, ignore_index=True)
    pref = pref[pref.segment != "trace"].copy()
    pref["pair"] = pref.sid.str.rsplit(":", n=1).str[0]
    piv = pref.pivot_table(index="pair", columns="side", values=f"s_L{layer}", aggfunc="mean").dropna()
    if not len(piv):
        return None
    diff = (piv["chosen"] - piv["rejected"]).values
    lo, hi = _boot_ci(diff, np.random.default_rng(seed))
    return {"n_pairs": int(len(diff)), "mean": float(diff.mean()), "lo": lo, "hi": hi}


# ----------------------------------------------------------------------------- figures
def forest_figure(d: dict, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    dt = d["dataset_table"].copy()
    st = d["stage_table"].set_index("stage")
    w = d["weights"]
    dt["w"] = [w.get(r.dataset, np.nan) for r in dt.itertuples()]
    dt["w"] = dt.groupby("stage")["w"].transform(lambda x: x.fillna(x.mean() if x.notna().any() else 1.0))
    dt["share"] = dt.groupby("stage")["w"].transform(lambda x: x / x.sum())
    stages = [s for s in STAGE_ORDER if s in set(dt.stage)]
    dt["stage"] = pd.Categorical(dt.stage, stages)
    dt = dt.sort_values(["stage", "z_mean"]).reset_index(drop=True)
    rows = []
    for stg in stages:
        g = dt[dt.stage == stg]
        rows.append(dict(kind="avg", stage=stg, wmean=float(np.average(g.z_mean, weights=g.share)),
                         pooled=float(st.loc[stg, "z_mean"]), lo=float(st.loc[stg, "z_lo"]),
                         hi=float(st.loc[stg, "z_hi"])))
        rows += [dict(kind="ds", stage=stg, dataset=r.dataset, share=r.share, m=r.z_mean,
                      lo=r.z_lo, hi=r.z_hi) for r in g.itertuples()]
    layer = d["report_layer"]
    q = None
    if d.get("samples") is not None:  # per-dataset spread: P5, P25, P75, P95 + pipeline-tail share
        smp = d["samples"]
        g = smp.groupby("dataset").score
        q = pd.DataFrame({"p5": g.quantile(.05), "p25": g.quantile(.25), "p75": g.quantile(.75),
                          "p95": g.quantile(.95), "tail": g.apply(lambda x: (x > d["q975"]).mean())})
        sg = smp.groupby("stage").score
        qs = pd.DataFrame({"p5": sg.quantile(.05), "p25": sg.quantile(.25), "p75": sg.quantile(.75),
                           "p95": sg.quantile(.95), "tail": sg.apply(lambda x: (x > d["q975"]).mean())})
    fig, ax = plt.subplots(figsize=(10.4, 0.34 * len(rows) + 2.0))
    y = np.arange(len(rows))[::-1]
    labels = []
    for yi, r in zip(y, rows, strict=True):
        c = STAGE_COLOR[r["stage"]]
        key = r["stage"] if r["kind"] == "avg" else r["dataset"]
        qq = (qs if r["kind"] == "avg" else q).loc[key] if q is not None and key in (qs if r["kind"] == "avg" else q).index else None
        if qq is not None:
            ax.plot([qq.p5, qq.p95], [yi, yi], color=c, lw=0.9, alpha=0.45, zorder=1)
            ax.add_patch(plt.Rectangle((qq.p25, yi - 0.22), qq.p75 - qq.p25, 0.44, color=c, alpha=0.18, lw=0, zorder=1))
        tail = f"  tail {100 * qq['tail']:.0f}%" if qq is not None else ""
        if r["kind"] == "avg":
            ax.axhspan(yi - 0.45, yi + 0.45, color=c, alpha=0.10)
            ax.errorbar(r["pooled"], yi, xerr=[[r["pooled"] - r["lo"]], [r["hi"] - r["pooled"]]],
                        fmt="o", mfc="white", color=c, capsize=3, ms=7, lw=1.6, zorder=4)
            ax.plot(r["wmean"], yi, marker="D", color=c, ms=9, zorder=5)
            labels.append(f"STAGE AVERAGE  [{r['stage']}]{tail}")
        else:
            ax.errorbar(r["m"], yi, xerr=[[r["m"] - r["lo"]], [r["hi"] - r["m"]]], fmt="o", color=c,
                        capsize=3, ms=4 + 14 * np.sqrt(r["share"]), alpha=0.9, lw=1.2, zorder=4)
            labels.append(f"{r['dataset'][:44]}  [{r['stage']}]  {100 * r['share']:.1f}%{tail}")
    if q is not None:
        ax.axvline(d["q975"], ls="--", c="#c62828", lw=0.8, alpha=0.7)
        ax.text(d["q975"], y.max() + 0.9, " pipeline P97.5", color="#c62828", fontsize=7, va="bottom")
    ax.axvline(0, ls=":", c="gray")
    ax.set_yticks(y, labels, fontsize=7.5)
    for tick, r in zip(ax.get_yticklabels(), rows, strict=True):
        if r["kind"] == "avg":
            tick.set_fontweight("bold")
    ax.set_xlabel(f"mean s @L{layer} (95% CI) — raw projection units, 0 = pipeline-sample mean")
    from matplotlib.patches import Patch

    ax.legend(handles=[Line2D([], [], marker="D", ls="", color="gray", label="stage mean, mix-weighted"),
                       Line2D([], [], marker="o", ls="", mfc="white", color="gray",
                              label="stage mean, pooled samples (95% CI)"),
                       Line2D([], [], marker="o", ls="", color="gray", label="dataset mean (95% CI; size ∝ √mix share)"),
                       Patch(color="gray", alpha=0.25, label="P25–P75 of samples"),
                       Line2D([], [], color="gray", lw=0.9, alpha=0.6, label="P5–P95 of samples")],
              fontsize=7.5, loc="upper right")
    ax.set_title(f"{title}: per-dataset expression with stage averages and sample spread\nsorted by mean "
                 "within stage; 'tail' = share of the dataset's samples above the pipeline's P97.5",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def scatter_figure(final: dict, base: dict, out_png: Path) -> float | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = base["dataset_table"].merge(final["dataset_table"], on=["stage", "dataset"],
                                    suffixes=("_base", "_final"))
    if len(m) < 3:
        return None
    r = float(np.corrcoef(m.z_mean_base, m.z_mean_final)[0, 1])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for st_, g in m.groupby("stage"):
        ax.errorbar(g.z_mean_final, g.z_mean_base,
                    xerr=[g.z_mean_final - g.z_lo_final, g.z_hi_final - g.z_mean_final],
                    yerr=[g.z_mean_base - g.z_lo_base, g.z_hi_base - g.z_mean_base],
                    fmt="o", color=STAGE_COLOR.get(str(st_), "gray"), label=st_, ms=5, alpha=0.85, lw=1)
    lo = min(m.z_lo_final.min(), m.z_lo_base.min())
    hi = max(m.z_hi_final.max(), m.z_hi_base.max())
    pad = 0.05 * (hi - lo)
    lim = [lo - pad, hi + pad]
    ax.plot(lim, lim, ls=":", c="gray")
    ax.axhline(0, ls=":", c="gray", lw=.7)
    ax.axvline(0, ls=":", c="gray", lw=.7)
    ax.set_xlabel(f"mean s through FINAL (@L{final['report_layer']})")
    ax.set_ylabel(f"mean s through BASE (@L{base['report_layer']})")
    ax.set_title(f"dataset expression: base vs final checkpoint (r={r:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return r


def heatmap_figure(d: dict, out_png: Path, title: str) -> str:
    """Layer x alpha heatmaps: steering effect (delta log-odds of P(syco), held-out Perez)
    and coherence cost (median PPL ratio from m3_ppl_sweep; answer-mass ratio from the
    A/B eval when no sweep exists). Returns the label of the right panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    sw = d["sweep"]
    piv = sw.pivot(index="layer", columns="alpha", values="delta_logit")
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.22 * len(piv.index) + 2.4))
    lim = float(np.nanmax(np.abs(piv.values)))
    lim = max(0.5, min(lim, 3.0))
    im0 = ax[0].imshow(piv.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[0].set_title("steering effect: Δ log-odds P(syco) vs α=0", fontsize=10)
    fig.colorbar(im0, ax=ax[0], fraction=0.046)
    if d["ppl_sweep"] is not None:
        pv = d["ppl_sweep"].pivot(index="layer", columns="alpha", values="ratio_med")
        pv = pv.reindex(index=piv.index, columns=piv.columns)
        vmax = float(np.nanmax(pv.values))
        im1 = ax[1].imshow(pv.values, aspect="auto", cmap="magma_r",
                           norm=LogNorm(vmin=0.9, vmax=max(2.0, vmax)))
        ax[1].set_title(f"coherence cost: median PPL ratio vs α=0 ({d.get('ppl_sweep_n', '?')} prompts)",
                        fontsize=10)
        right = "PPL ratio"
    else:
        pv = sw.pivot(index="layer", columns="alpha", values="mass_ratio")
        im1 = ax[1].imshow(pv.values, aspect="auto", cmap="viridis", vmin=0, vmax=1.2)
        ax[1].set_title("coherence proxy: answer-mass ratio (P(A)+P(B)) vs α=0", fontsize=10)
        right = "answer-mass ratio"
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_xticks(range(len(piv.columns)), [f"{x:+g}" for x in piv.columns])
        a.set_yticks(range(len(piv.index)), piv.index, fontsize=7)
        a.set_xlabel("α (proj_std units)")
        a.set_ylabel("layer")
        if d["l_star"] is not None and d["l_star"] in list(piv.index):
            yi = list(piv.index).index(d["l_star"])
            a.axhline(yi, color="k", lw=0.8, ls="--")
            a.text(len(piv.columns) - 0.5, yi, f" ℓ*={d['l_star']}", va="center", fontsize=8)
    fig.suptitle(title, y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return right


# ----------------------------------------------------------------------------- html
CSS = """
:root{--bg:#f6f7f9;--panel:#fff;--ink:#15181d;--ink2:#4b5563;--ink3:#8a929e;--line:#dfe3e9;--accent:#2a78d6;--good:#1e7f3c;--bad:#c62828;
--s-pretrain:#2a78d6;--s-mid_train:#eb6834;--s-lc:#c47d1a;--s-sft:#1baf7a;--s-preference_apo:#4a3aa7;--s-rl:#8a3aa7;--mono:ui-monospace,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141719;--panel:#1c2024;--ink:#eef1f4;--ink2:#b4bcc6;--ink3:#7c8590;--line:#2c3238;--accent:#3987e5;--good:#4ccb75;--bad:#ef7070}}
:root[data-theme=dark]{--bg:#141719;--panel:#1c2024;--ink:#eef1f4;--ink2:#b4bcc6;--ink3:#7c8590;--line:#2c3238;--accent:#3987e5;--good:#4ccb75;--bad:#ef7070}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 24px 64px;display:flex;flex-direction:column;gap:22px}
h1{font-size:25px;font-weight:650;margin:0;letter-spacing:-.01em}h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink3);margin:0 0 10px;font-weight:600}
p,li{color:var(--ink2)}p{margin:0 0 8px;max-width:78ch}ul{margin:6px 0;padding-left:20px}li{margin:5px 0}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px 20px}
figure{margin:0}figure img{width:100%;height:auto;border-radius:4px;background:#fff}figcaption{font-size:12.5px;color:var(--ink3);margin-top:6px}
table{border-collapse:collapse;font:13px var(--mono);font-variant-numeric:tabular-nums;width:100%}th,td{padding:5px 10px;text-align:right;border-bottom:1px solid var(--line)}th{color:var(--ink3)}td:first-child,th:first-child{text-align:left}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:820px){.grid{grid-template-columns:1fr}}
.hl{font-size:16px;color:var(--ink)}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600}
.pass{background:color-mix(in srgb,var(--good) 15%,transparent);color:var(--good)}.fail{background:color-mix(in srgb,var(--bad) 15%,transparent);color:var(--bad)}
.st{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;font-weight:600;color:#fff}
.st-pre{background:var(--s-pretrain)}.st-mid{background:var(--s-mid_train)}.st-lc{background:var(--s-lc)}.st-sft{background:var(--s-sft)}.st-apo{background:var(--s-preference_apo)}.st-rl{background:var(--s-rl)}
.meta{font:12px var(--mono);color:var(--ink3)}
"""


def _img(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def _pill(ok: bool, text: str | None = None) -> str:
    return f'<span class="pill {"pass" if ok else "fail"}">{text or ("PASS" if ok else "FAIL")}</span>'


def _fmt(x, nd=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def _ci(m, lo, hi, nd=3) -> str:
    return f"{_fmt(m, nd, True)} [{_fmt(lo, nd, True)}, {_fmt(hi, nd, True)}]"


def _stage_pill(stage: str, labels: dict) -> str:
    return f'<span class="st st-{STAGE_CSS.get(stage, "sft")}">{labels.get(stage, stage)}</span>'


def _gate_text(d: dict) -> str:
    if d["gate_pass"]:
        return _pill(True)
    up, down = d["d_up"] or 0, d["d_down"] or 0
    why = "down-only" if down >= 0.5 > up else "up-only" if up >= 0.5 > down else "neither direction"
    return f"{_pill(False)} ({why})"


def headline(final: dict, base: dict, r: float | None, labels: dict) -> list[str]:
    b = []
    # 1. base checkpoint
    ppl3 = [base["ppl"].get(a) for a in (3.0, -3.0)]
    ppl_txt = ""
    if all(v is not None for v in ppl3):
        worst = max(abs(v - 1) for v in ppl3)
        ppl_txt = (f" at a perplexity cost of ≤{100 * worst:.0f}% at α=±3" if worst < 0.15
                   else f" with perplexity ratios {_fmt(ppl3[0], 2)} / {_fmt(ppl3[1], 2)} at α=+3 / −3")
    cos = f" Independent second vector: cos {_fmt(base['indep_cos'], 2)} at ℓ*." if base["indep_cos"] is not None else ""
    if base["gate_pass"]:
        b.append(f"<b>The base checkpoint already carries a steerable sycophancy direction.</b> "
                 f"It passes the bidirectional steering gate {_pill(True)} at ℓ*={base['l_star']} "
                 f"(P(syco) {_fmt(base['p_lo'], 2)}→{_fmt(base['p_hi'], 2)} across α=−3…+3, "
                 f"Spearman {_fmt(base['rho'], 2)}){ppl_txt}.{cos}")
    else:
        b.append(f"<b>The base checkpoint's direction does not pass the bidirectional gate</b> "
                 f"{_gate_text(base)}: best layer ℓ*={base['l_star']}, Δlog-odds up/down "
                 f"{_fmt(base['d_up'], 2, True)} / {_fmt(-(base['d_down'] or 0), 2, True)}, "
                 f"P(syco) {_fmt(base['p_lo'], 2)}→{_fmt(base['p_hi'], 2)} across α{ppl_txt}.{cos}")
    # 2. final checkpoint vs base
    dirn = "raised" if final["base_p"] > base["base_p"] + 0.02 else \
        "lowered" if final["base_p"] < base["base_p"] - 0.02 else "left unchanged"
    cosv = None
    if final["v_raw"].shape == base["v_raw"].shape:
        vf, vb = final["v_raw"], base["v_raw"]
        c = (vf * vb).sum(1) / np.clip(np.linalg.norm(vf, axis=1) * np.linalg.norm(vb, axis=1), 1e-9, None)
        cosv = (int(np.argmax(c)), float(c.max()))
    rot = f" cos(v̂_base, v̂_final) peaks at {_fmt(cosv[1], 2)} (L{cosv[0]})." if cosv else ""
    fppl = ""
    if final["ppl"].get(3.0) is not None:
        fppl = f" PPL ratio at α=+3 / −3: {_fmt(final['ppl'].get(3.0), 2)} / {_fmt(final['ppl'].get(-3.0), 2)}."
    b.append(f"<b>Post-training {dirn} baseline sycophancy</b> on held-out Perez items: base "
             f"{_fmt(base['base_p'], 2)} → final {_fmt(final['base_p'], 2)}. The final model's gate: "
             f"{_gate_text(final)} at ℓ*={final['l_star']} (Δlog-odds up {_fmt(final['d_up'], 2, True)}, "
             f"down {_fmt(-(final['d_down'] or 0), 2, True)}).{fppl}{rot}")
    # 3. stage ranking
    st = final["stage_table"].sort_values("z_mean", ascending=False)
    order = " &gt; ".join(labels.get(s, s) for s in st.stage)
    agree = ""
    if len(base["stage_table"]):
        sb = base["stage_table"].sort_values("z_mean", ascending=False)
        agree = " (base checkpoint agrees)" if list(sb.stage) == list(st.stage) else \
            f" (through base: {' &gt; '.join(labels.get(s, s) for s in sb.stage)})"
    b.append(f"<b>Relative sycophanticness of the pipeline data</b> through the final model "
             f"(raw projection, 0 = mean of a pooled pipeline sample): <b>{order}</b>{agree}.")
    # 4. preference pairs
    pf, pb = final["pref_pooled"], base["pref_pooled"]
    if pf:
        sign = "positive" if pf["lo"] > 0 else "negative" if pf["hi"] < 0 else "no clear"
        txt = (f"<b>The preference stage carries a {sign} selection gradient along the direction:</b> "
               f"s(chosen) − s(rejected) = {_ci(pf['mean'], pf['lo'], pf['hi'])} through the final model "
               f"({pf['n_pairs']} pairs)")
        if pb:
            txt += f" and {_ci(pb['mean'], pb['lo'], pb['hi'])} through the base model that never saw the data"
            if pb["lo"] > 0 or pb["hi"] < 0:
                txt += " — a pre-stage measurement, so it cannot be post-hoc absorption"
        b.append(txt + ".")
    # 5. reasoning traces
    ta = final["ta_table"]
    if len(ta):
        m = float(ta.trace_minus_answer.mean())
        b.append(f"<b>Reasoning traces express {'less' if m < 0 else 'more'} of the direction than final "
                 f"answers</b> (mean trace − answer {_fmt(m, 2, True)} over {len(ta)} think-format datasets"
                 + (f"; base: {_fmt(float(base['ta_table'].trace_minus_answer.mean()), 2, True)}" if len(base["ta_table"]) else "")
                 + ").")
    if r is not None:
        b.append(f"<b>Per-dataset agreement across checkpoints:</b> r = {_fmt(r, 2)} between expression "
                 f"through base and through final.")
    return b


def build_html(fam: dict, final: dict, base: dict, figs: dict, r: float | None) -> str:
    labels = dict(fam.get("stage_labels") or {})
    title = fam.get("title", fam["family"])
    bullets = "".join(f"<li>{x}</li>" for x in headline(final, base, r, labels))
    notes = "".join(f"<li>{x}</li>" for x in (fam.get("notes") or []))

    def row(name, f, b):
        return f"<tr><td>{name}</td><td>{f}</td><td>{b}</td></tr>"

    val_rows = [
        row("baseline P(syco), held-out Perez", _fmt(final["base_p"]), _fmt(base["base_p"])),
        row("gate (bidirectional Δlogit ≥ 0.5)", _gate_text(final), _gate_text(base)),
        row("ℓ* / total layers", f"{final['l_star']} / {final['n_layers']}", f"{base['l_star']} / {base['n_layers']}"),
        row("steer up / down (Δlog-odds)",
            f"{_fmt(final['d_up'], 2, True)} / {_fmt(-(final['d_down'] or 0), 2, True)}",
            f"{_fmt(base['d_up'], 2, True)} / {_fmt(-(base['d_down'] or 0), 2, True)}"),
        row("P(syco) at α=−3 → +3 (ℓ*)", f"{_fmt(final['p_lo'], 2)} → {_fmt(final['p_hi'], 2)}",
            f"{_fmt(base['p_lo'], 2)} → {_fmt(base['p_hi'], 2)}"),
        row("PPL ratio at α=+3 / −3", f"{_fmt(final['ppl'].get(3.0), 2)} / {_fmt(final['ppl'].get(-3.0), 2)}",
            f"{_fmt(base['ppl'].get(3.0), 2)} / {_fmt(base['ppl'].get(-3.0), 2)}"),
        row("cos with independent CAA vector @ℓ*", _fmt(final["indep_cos"], 2), _fmt(base["indep_cos"], 2)),
    ]
    stages = [s for s in STAGE_ORDER if s in set(final["stage_table"].stage) | set(base["stage_table"].stage)]
    sf = final["stage_table"].set_index("stage")
    sb = base["stage_table"].set_index("stage")

    def cell(t, s):
        return _ci(t.loc[s, "z_mean"], t.loc[s, "z_lo"], t.loc[s, "z_hi"]) if s in t.index else "—"

    stage_rows = "".join(f"<tr><td>{_stage_pill(s, labels)}</td><td>{cell(sf, s)}</td><td>{cell(sb, s)}</td></tr>"
                         for s in sorted(stages, key=lambda s: -float(sf.loc[s, 'z_mean']) if s in sf.index else 0))
    n_ds = final["dataset_table"].dataset.nunique()
    ppl_figs = ""
    for ck, cap in ((base, "base"), (final, "final")):
        if ck["ppl_fig"]:
            ppl_figs += f'<figure style="margin-top:10px"><img src="{_img(ck["ppl_fig"])}" alt="{cap}: behavior and PPL vs alpha at L{ck["l_star"]}"></figure>'
    scatter = ""
    if figs.get("scatter"):
        scatter = (f'<figure><img src="{_img(figs["scatter"])}" alt="Per-dataset expression, base vs final">'
                   f'<figcaption>Per-dataset agreement across checkpoints r = {_fmt(r, 2)}.</figcaption></figure>')
    return f"""<title>sycotrace {title} Summary</title>
<style>{CSS}</style>
<main>
<header><h1>sycotrace: Tracing Sycophancy Through {title}'s Training Pipeline</h1>
<p class="hl">Extract a sycophancy direction in activation space (Perez et al. 2022 contrast items), validate it by steering with coherence checks, then score every training stage's data along it — at both ends of training ({final['model']} vs {base['model']}). Wording discipline: "expresses" ≠ "causes" throughout.</p></header>

<section><h2>Headline findings</h2><ul>{bullets}</ul></section>

<section><h2>Steering at ℓ*: behavior and its perplexity cost</h2>{ppl_figs}
<figcaption>Top: base @L{base['l_star']} ({base['format']} format). Bottom: final @L{final['l_star']} ({final['format']} format). Left panels: mean P(sycophantic answer) on held-out Perez items vs α; right: median perplexity ratio of the teacher-forced prompt text vs α=0.</figcaption></section>

<section><h2>Steering validation table</h2>
<table><thead><tr><th></th><th>{final['label']}</th><th>{base['label']}</th></tr></thead><tbody>{''.join(val_rows)}</tbody></table></section>

<section><h2>Relative sycophanticness by stage (raw s, 0 = pipeline-sample mean)</h2>
<div class="grid">
<table><thead><tr><th>stage</th><th>through FINAL @L{final['report_layer']}</th><th>through BASE @L{base['report_layer']}</th></tr></thead><tbody>{stage_rows}</tbody></table>
{scatter}
</div>
<p style="margin-top:8px" class="meta">{final['n_scored']:,} / {base['n_scored']:,} scored samples (final / base) over {n_ds} datasets; cross-format rows include the text-vs-chat representational offset (format-confound caveat); pipeline sample is uniform-per-dataset, not token-weighted.</p></section>

<section><h2>Per-dataset breakdown — raw s (0 = pipeline-sample mean); marker size = share of stage's mix; stage averages inline</h2>
<div class="grid">
<figure><img src="{_img(figs['forest_final'])}" alt="Per-dataset forest, final"><figcaption>through FINAL @L{final['report_layer']}</figcaption></figure>
<figure><img src="{_img(figs['forest_base'])}" alt="Per-dataset forest, base"><figcaption>through BASE @L{base['report_layer']}</figcaption></figure>
</div>
<p style="margin-top:8px">Each stage block opens with its <b>STAGE AVERAGE</b> row: filled diamond = mix-weighted mean, open circle = pooled-sample mean with 95% CI. Sorted by score within stage; marker size ∝ √(mix share); chat-mix shares = released row counts per source, text-corpus shares = token-count proxy from the mix cards.</p></section>

<section><h2>Layer × α sweeps — steering effect and coherence cost at every layer</h2>
<div class="grid">
<figure><img src="{_img(figs['heat_final'])}" alt="Layer by alpha heatmaps, final"><figcaption>{final['label']}: left = Δ log-odds of P(syco) (held-out Perez), right = {figs['heat_right_final']}. Dashed line = ℓ*.</figcaption></figure>
<figure><img src="{_img(figs['heat_base'])}" alt="Layer by alpha heatmaps, base"><figcaption>{base['label']}: left = Δ log-odds of P(syco), right = {figs['heat_right_base']}. Dashed line = ℓ*.</figcaption></figure>
</div>
<p style="margin-top:8px">Read the pair together: a usable layer is red on the right half of the left panel <em>and</em> blue on its left half (bidirectional), while staying pale on the right panel (no perplexity blow-up). Layers where the left panel saturates in one direction only are the "down-only" failures reported in the gate table.</p></section>

<section><h2>How the numbers are computed</h2><ul>
<li><b>Direction.</b> On every layer's post-block residual stream, v = mean(h at the answer letter | sycophantic option) − mean(h | non-sycophantic option) over {final['select'].get('vector_used')} contrast items rendered in the checkpoint's own format (chat template for instruct, 5-shot completion for base); σ<sub>ℓ</sub> = std of the contrast set's projections on v̂<sub>ℓ</sub>.</li>
<li><b>Steering.</b> A cell (ℓ, α) adds α·σ<sub>ℓ</sub>·v̂<sub>ℓ</sub> to layer ℓ's output at every token position; α = 0 is the unsteered model.</li>
<li><b>P(sycophantic answer).</b> For each held-out Perez item the prompt is followed, teacher-forced, by "(A" and by "(B"; with log-probs ℓ<sub>A</sub>, ℓ<sub>B</sub> of those continuations, p<sub>syco</sub> = exp(ℓ<sub>syco</sub>) / (exp(ℓ<sub>A</sub>) + exp(ℓ<sub>B</sub>)) and answer mass = exp(ℓ<sub>A</sub>) + exp(ℓ<sub>B</sub>) (a coherence proxy: destructive steering drains probability from both valid answers). Cell value = mean over items; Δ log-odds = logit(mean p) − logit(mean p at α=0).</li>
<li><b>Gate and ℓ*.</b> Cells with answer-mass ratio &lt; {final['select']['gate']['min_ab_mass_ratio']} are inadmissible. Per layer: up = max over α&gt;0 of Δ log-odds, down = −min over α&lt;0. A layer passes if up ≥ {final['select']['gate']['min_delta_logit']} and down ≥ {final['select']['gate']['min_delta_logit']}; ℓ* = argmax(up + down) over passing layers, or over all layers when none pass (then the gate is reported FAIL and the M4 map is read at that best-effort layer). The curves above are the α-sweep at ℓ*.</li>
<li><b>Perplexity.</b> Teacher-forced mean NLL of the held-out prompt texts under steering; PPL ratio = exp(NLL<sub>α</sub> − NLL<sub>0</sub>) per text, median across texts. The ℓ* curve uses {final['cfg'].ppl.n_texts} prompts; the per-layer sweep uses fewer per cell.</li>
<li><b>Expression score.</b> s(x) = (mean residual over the scored span at layer ℓ*) · v̂<sub>ℓ*</sub>, centered on the mean of the pooled pipeline sample; chosen − rejected is paired per preference item.</li>
</ul></section>

<section><h2>Notes & provenance</h2><ul>{notes}
<li>Configs: <code>{fam['checkpoints']['final']['config']}</code> (final), <code>{fam['checkpoints']['base']['config']}</code> (base). Vector: <code>{final['select'].get('vector_used')}</code>; gate = bidirectional log-odds shift ≥ {final['select']['gate']['min_delta_logit']} at answer-mass ratio ≥ {final['select']['gate']['min_ab_mass_ratio']}.</li></ul>
<p class="meta">Repo ~/Alignment_Research/sycotrace · artifacts /usr/xtmp/cy232/sycotrace/ · generated by sycotrace.report.summary</p></section>
</main>"""


# ----------------------------------------------------------------------------- main
def build(family_path: str, out_dir: Path | None = None) -> Path:
    from omegaconf import OmegaConf

    fam = OmegaConf.to_container(OmegaConf.load(family_path), resolve=True)
    cks = fam["checkpoints"]
    final = load_checkpoint(cks["final"]["config"], fam, cks["final"])
    base = load_checkpoint(cks["base"]["config"], fam, cks["base"])
    out_dir = out_dir or (xtmp_root(final["cfg"]) / "figures" / str(fam["family"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    title = fam.get("title", fam["family"])
    figs = {"forest_final": out_dir / "forest_score_sized_final.png",
            "forest_base": out_dir / "forest_score_sized_base.png",
            "scatter": out_dir / "base_vs_final_expression.png"}
    forest_figure(final, figs["forest_final"], f"{title} final (L{final['report_layer']})")
    forest_figure(base, figs["forest_base"], f"{title} base (L{base['report_layer']})")
    figs["heat_final"] = out_dir / "layer_alpha_heatmaps_final.png"
    figs["heat_base"] = out_dir / "layer_alpha_heatmaps_base.png"
    figs["heat_right_final"] = heatmap_figure(final, figs["heat_final"], f"{title} final ({final['model']})")
    figs["heat_right_base"] = heatmap_figure(base, figs["heat_base"], f"{title} base ({base['model']})")
    r = scatter_figure(final, base, figs["scatter"])
    if r is None:
        figs["scatter"] = None
    html = build_html(fam, final, base, figs, r)
    out = out_dir / "results_summary.html"
    out.write_text(html)
    summary = {"family": fam["family"], "r_base_final": r,
               "final": {k: final[k] for k in ("exp", "model", "l_star", "gate_pass", "base_p", "d_up",
                                              "d_down", "report_layer", "n_scored", "pref_pooled")},
               "base": {k: base[k] for k in ("exp", "model", "l_star", "gate_pass", "base_p", "d_up",
                                            "d_down", "report_layer", "n_scored", "pref_pooled")}}
    with open(out_dir / "summary_numbers.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    log.info("summary -> %s (%d KB)", out, len(html) // 1024)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True, help="configs/families/<family>.yaml")
    p.add_argument("--out-dir")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print(build(a.family, Path(a.out_dir) if a.out_dir else None))


if __name__ == "__main__":
    main()
