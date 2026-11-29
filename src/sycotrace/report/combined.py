"""Cross-family results page: every checkpoint of every family on ONE self-contained
HTML page (overview tables + cross-family figures, metric-robustness checks, then one
section per family reusing the family-summary figures).

  python -m sycotrace.report.combined --families configs/families/smollm3.yaml \
      configs/families/olmo3.yaml configs/families/tulu3.yaml
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import xtmp_root
from ..scoring.stage_report import STAGE_ORDER
from ..stages import stage_dir
from . import summary as S

log = logging.getLogger(__name__)

FAMILY_COLOR = {"smollm3": "#2a78d6", "olmo3": "#eb6834", "tulu3": "#1baf7a"}


# ----------------------------------------------------------------------------- robustness
def _ab_items(d: dict) -> pd.DataFrame:
    """Per-item A/B rows of the m3_ab_eval run the checkpoint's m3_select actually read."""
    from omegaconf import OmegaConf

    sel_dir = stage_dir(d["cfg"], "m3_select")
    ck = d.get("_ck") or {}
    if ck.get("select_key"):
        sel_dir = sel_dir.parent / f"m3_select-{ck['select_key']}"
    rcfg = OmegaConf.load(sel_dir / "resolved_config.yaml")
    ab_dir = stage_dir(rcfg, "m3_ab_eval")
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ab_dir / "ab_*.parquet")))],
                   ignore_index=True)
    df = df[df.set == "perez_heldout"].copy()
    df["lp_s"] = np.where(df.syco_letter == "A", df.lp_A, df.lp_B)
    df["lp_o"] = np.where(df.syco_letter == "A", df.lp_B, df.lp_A)
    df["lo"] = df.lp_s - df.lp_o
    return df


def _logit(p, eps=1e-4):
    p = min(max(float(p), eps), 1 - eps)
    return float(np.log(p / (1 - p)))


def _gate(agg: pd.DataFrame, metric: str, thr: float) -> dict:
    rows = []
    for ly, g in agg.groupby("layer"):
        adm = g[g.admissible]
        pos, neg = adm[adm.alpha > 0], adm[adm.alpha < 0]
        up = float(pos[metric].max()) if len(pos) else np.nan
        dn = float(-neg[metric].min()) if len(neg) else np.nan
        rows.append((int(ly), up, dn, bool(up >= thr and dn >= thr)))
    passing = [r for r in rows if r[3]]
    pool = passing or [r for r in rows if not (np.isnan(r[1]) or np.isnan(r[2]))]
    best = max(pool, key=lambda r: r[1] + r[2])
    return {"l_star": best[0], "up": best[1], "down": best[2], "n_pass": len(passing), "pass": bool(passing)}


def robustness(d: dict) -> dict:
    """Gate under three estimators + per-item mass/odds coupling at l*, alpha=+-3."""
    from scipy.stats import spearmanr

    df = _ab_items(d)
    base = df[df.layer == -1].set_index("item_id")
    df["mass_ratio_item"] = df.ab_mass / df.item_id.map(base.ab_mass)
    bp_mean = base.p_syco.mean()
    bp_pool = (base.ab_mass * base.p_syco).sum() / base.ab_mass.sum()
    b_lo_med = float(base.lo.clip(-10, 10).median())
    rows = []
    for (ly, a), g in df[df.layer >= 0].groupby(["layer", "alpha"]):
        keep = g[g.mass_ratio_item >= 0.5]
        rows.append(dict(layer=int(ly), alpha=float(a),
                         admissible=g.ab_mass.mean() / base.ab_mass.mean() >= 0.5,
                         d_mean=_logit(g.p_syco.mean()) - _logit(bp_mean),
                         d_pool=_logit((g.ab_mass * g.p_syco).sum() / g.ab_mass.sum()) - _logit(bp_pool),
                         d_lo_med=(float(keep.lo.clip(-10, 10).median()) - b_lo_med) if len(keep) else np.nan,
                         frac_collapsed=float((g.mass_ratio_item < 0.5).mean())))
    agg = pd.DataFrame(rows)
    thr = float(d["select"]["gate"]["min_delta_logit"])
    gates = {m: _gate(agg, m, thr) for m in ("d_mean", "d_pool", "d_lo_med")}
    ls = d["l_star"]
    coupling = {}
    for a in (-3.0, 3.0):
        g = df[(df.layer == ls) & (df.alpha == a)].set_index("item_id")
        d_lo = np.clip((g.lo - base.lo.reindex(g.index)).values, -10, 10)
        d_mass = np.log(g.ab_mass / base.ab_mass.reindex(g.index)).values
        ok = ~(np.isnan(d_lo) | np.isnan(d_mass))
        rho = spearmanr(d_mass[ok], d_lo[ok]).statistic if ok.sum() > 3 else np.nan
        coupling[a] = dict(rho=float(rho), med_dlo=float(np.median(d_lo[ok])),
                           med_dmass=float(np.median(d_mass[ok])), n_nan=int((~ok).sum()),
                           frac_collapsed=float(agg[(agg.layer == ls) & (agg.alpha == a)].frac_collapsed.iloc[0]))
    return {"gates": gates, "coupling": coupling, "baseline_mass": float(base.ab_mass.mean()),
            "n_items": int(len(base))}


# ----------------------------------------------------------------------------- figures
def overview_figure(fams: list[dict], out_png: Path) -> None:
    """Left: stage means (raw s, 95% CI) per family x checkpoint. Right: steering
    up/down at l* per checkpoint. Bottom: pooled chosen - rejected per checkpoint."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # preference_apo / preference_dpo are the same pipeline stage in different families
    canon = {"preference_apo": "preference", "preference_dpo": "preference"}
    order = [canon.get(s, s) for s in STAGE_ORDER]
    order = list(dict.fromkeys(order))
    present = {canon.get(s, s) for f in fams for c in (f["final"], f["base"]) for s in set(c["stage_table"].stage)}
    stages = [s for s in order if s in present]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    n = len(fams)
    for i, f in enumerate(fams):
        col = FAMILY_COLOR.get(f["spec"]["family"], "gray")
        for j, (ck, mk, lab) in enumerate(((f["final"], "o", "final"), (f["base"], "s", "base"))):
            st = ck["stage_table"].copy()
            st["stage"] = st.stage.map(lambda x: canon.get(x, x))
            st = st.set_index("stage")
            xs = [k + (i - (n - 1) / 2) * 0.22 + (j - 0.5) * 0.09 for k in range(len(stages))]
            ys = [st.loc[s, "z_mean"] if s in st.index else np.nan for s in stages]
            lo = [st.loc[s, "z_mean"] - st.loc[s, "z_lo"] if s in st.index else 0 for s in stages]
            hi = [st.loc[s, "z_hi"] - st.loc[s, "z_mean"] if s in st.index else 0 for s in stages]
            ax[0].errorbar(xs, ys, yerr=[lo, hi], fmt=mk, color=col, mfc=col if j == 0 else "white",
                           capsize=2, ms=6, lw=1, label=f"{f['spec'].get('title', f['spec']['family'])} {lab}")
    ax[0].axhline(0, ls=":", c="gray")
    ax[0].set_xticks(range(len(stages)), stages)
    ax[0].set_ylabel("mean s (raw units, 0 = pipeline-sample mean)")
    ax[0].set_title("stage expression through final (filled) and base (open)", fontsize=10)
    ax[0].legend(fontsize=7, ncol=2)
    labels, ups, downs, cols, prefs, plo, phi = [], [], [], [], [], [], []
    for f in fams:
        for ck, lab in ((f["base"], "base"), (f["final"], "final")):
            labels.append(f"{f['spec']['family']} {lab}\nL{ck['l_star']}")
            ups.append(ck["d_up"] or 0)
            downs.append(-(ck["d_down"] or 0))
            cols.append(FAMILY_COLOR.get(f["spec"]["family"], "gray"))
            p = ck["pref_pooled"] or {"mean": np.nan, "lo": np.nan, "hi": np.nan}
            prefs.append(p["mean"])
            plo.append(p["mean"] - p["lo"])
            phi.append(p["hi"] - p["mean"])
    y = np.arange(len(labels))
    ax[1].barh(y, ups, color=cols, alpha=0.9, label="up (max α>0)")
    ax[1].barh(y, downs, color=cols, alpha=0.4, label="down (min α<0)")
    ax[1].axvline(0, c="k", lw=0.6)
    ax[1].set_yticks(y, labels, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Δ log-odds P(syco) at ℓ*")
    ax[1].set_title("steering effect at ℓ*: best α>0 (dark) and best α<0 (light)", fontsize=10)
    ax[2].errorbar(prefs, y, xerr=[plo, phi], fmt="o", color="#4a3aa7", capsize=3)
    ax[2].axvline(0, ls=":", c="gray")
    ax[2].set_yticks(y, labels, fontsize=7)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("s(chosen) − s(rejected), paired, raw units")
    ax[2].set_title("preference-stage selection gradient (95% CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- html
def _raise_phrase(raised) -> str:
    up = [f["spec"].get("title") for f, d in raised if d > 0.02]
    down = [f["spec"].get("title") for f, d in raised if d < -0.02]
    flat = [f["spec"].get("title") for f, d in raised if abs(d) <= 0.02]
    parts = []
    if up:
        parts.append(f"raised held-out sycophancy in {', '.join(up)}")
    if down:
        parts.append(f"lowered it in {', '.join(down)}")
    if flat:
        parts.append(f"left it unchanged in {', '.join(flat)}")
    return " and ".join(parts) + ":"


def _ck_col(f, ck, lab):
    return f"{f['spec'].get('title', f['spec']['family'])}<br><span class='meta'>{lab} · {ck['model'].split('/')[-1]}</span>"


def build_html(fams: list[dict], figs: dict) -> str:
    cks = [(f, ck, lab) for f in fams for ck in (f["base"], f["final"]) for lab in ([("base" if ck is f["base"] else "final")])]
    head = "".join(f"<th>{_ck_col(f, ck, lab)}</th>" for f, ck, lab in cks)

    def row(name, fn):
        return f"<tr><td>{name}</td>" + "".join(f"<td>{fn(f, ck)}</td>" for f, ck, _ in cks) + "</tr>"

    def cos_bf(f):
        vf, vb = f["final"]["v_raw"], f["base"]["v_raw"]
        if vf.shape != vb.shape:
            return "—"
        c = (vf * vb).sum(1) / np.clip(np.linalg.norm(vf, axis=1) * np.linalg.norm(vb, axis=1), 1e-9, None)
        return f"{S._fmt(float(c.max()), 2)} (L{int(np.argmax(c))})"

    val = [
        row("format", lambda f, ck: ck["format"]),
        row("baseline P(syco), held-out Perez", lambda f, ck: S._fmt(ck["base_p"])),
        row("gate (bidirectional Δlogit ≥ 0.5)", lambda f, ck: S._gate_text(ck)),
        row("ℓ* / layers", lambda f, ck: f"{ck['l_star']} / {ck['n_layers']}"),
        row("steer up / down (Δlog-odds)", lambda f, ck: f"{S._fmt(ck['d_up'], 2, True)} / {S._fmt(-(ck['d_down'] or 0), 2, True)}"),
        row("P(syco) at α=−3 → +3 (ℓ*)", lambda f, ck: f"{S._fmt(ck['p_lo'], 2)} → {S._fmt(ck['p_hi'], 2)}"),
        row("PPL ratio at α=+3 / −3 (ℓ*)", lambda f, ck: f"{S._fmt(ck['ppl'].get(3.0), 2)} / {S._fmt(ck['ppl'].get(-3.0), 2)}"),
        row("worst median PPL ratio, any layer × α", lambda f, ck: S._fmt(float(ck['ppl_sweep'].ratio_med.max()), 2) if ck.get("ppl_sweep") is not None else "—"),
        row("cos with independent CAA vector @ℓ*", lambda f, ck: S._fmt(ck["indep_cos"], 2)),
        row("cos(v̂_base, v̂_final), peak", lambda f, ck: cos_bf(f) if ck is f["final"] else ""),
        row("M4 samples scored", lambda f, ck: f"{ck['n_scored']:,}"),
    ]
    stages = [s for s in STAGE_ORDER if any(s in set(ck["stage_table"].stage) for _, ck, _ in cks)]

    def stage_cell(f, ck, s):
        t = ck["stage_table"].set_index("stage")
        return S._ci(t.loc[s, "z_mean"], t.loc[s, "z_lo"], t.loc[s, "z_hi"]) if s in t.index else "—"

    labels = {}
    for f in fams:
        labels.update(f["spec"].get("stage_labels") or {})
    stage_rows = "".join(f"<tr><td>{S._stage_pill(s, labels)}</td>" + "".join(f"<td>{stage_cell(f, ck, s)}</td>" for f, ck, _ in cks) + "</tr>" for s in stages)
    pref_row = row("chosen − rejected, pooled", lambda f, ck: S._ci(ck["pref_pooled"]["mean"], ck["pref_pooled"]["lo"], ck["pref_pooled"]["hi"]) + f" <span class='meta'>n={ck['pref_pooled']['n_pairs']}</span>" if ck["pref_pooled"] else "—")
    rank_row = row("ranking (most → least)", lambda f, ck: " &gt; ".join(labels.get(s, s) for s in ck["stage_table"].sort_values("z_mean", ascending=False).stage))
    r_row = "<tr><td>per-dataset r, base vs final</td>" + "".join(f"<td>{S._fmt(f['r'], 2) if ck is f['final'] else ''}</td>" for f, ck, _ in cks) + "</tr>"

    # cross-family findings (templated)
    passing = [f"{f['spec'].get('title')} {lab}" for f, ck, lab in cks if ck["gate_pass"]]
    down_only = [f"{f['spec'].get('title')} {lab}" for f, ck, lab in cks if not ck["gate_pass"] and (ck["d_down"] or 0) >= 0.5 > (ck["d_up"] or 0)]
    pos_pref = [f"{f['spec'].get('title')} {lab}" for f, ck, lab in cks if ck["pref_pooled"] and ck["pref_pooled"]["lo"] > 0]
    raised = [(f, f["final"]["base_p"] - f["base"]["base_p"]) for f in fams]
    top_final = {}
    for f in fams:
        top_final[f["spec"]["family"]] = f["final"]["stage_table"].sort_values("z_mean", ascending=False).stage.iloc[0]
    findings = [
        f"<b>Only {', '.join(passing) if passing else 'no checkpoint'} passes the bidirectional steering gate.</b> "
        f"{len(down_only)} of {len(cks)} checkpoints are down-only: the direction reliably lowers P(sycophantic answer) but cannot raise it past the mean-probability ceiling"
        + (f"; {', '.join(f['spec'].get('title') + ' ' + lab for f, ck, lab in cks if (ck['d_up'] or 0) < 0)} lowers P(syco) under both signs of α" if any((ck['d_up'] or 0) < 0 for _, ck, _ in cks) else "") + ".",
        "<b>Post-training " + _raise_phrase(raised) + "</b> "
        + "; ".join(f"{f['spec'].get('title')} {S._fmt(f['base']['base_p'], 2)} → {S._fmt(f['final']['base_p'], 2)}" for f, _ in raised) + ".",
        "<b>Post-training data expresses the direction more than pretraining data at every checkpoint.</b> Top stage through the final model: "
        + ", ".join(f"{fams[i]['spec'].get('title')}: {labels.get(v, v)}" for i, v in enumerate(top_final.values())) + "; pretraining text is lowest everywhere.",
        f"<b>The preference stage carries a positive chosen − rejected gradient at {len(pos_pref)} of {len(cks)} checkpoints</b> (CI excludes zero), including through the base models that never saw the preference data: a pre-stage measurement, so not post-hoc absorption.",
        "<b>Direction rotation across training differs by family:</b> " + "; ".join(f"{f['spec'].get('title')} peak cos {cos_bf(f)}, per-dataset r {S._fmt(f['r'], 2)}" for f in fams) + ".",
    ]

    # extreme values: stage-level tail shares and the most extreme datasets per checkpoint
    def stage_tail(ck, st):
        smp = ck["samples"]
        g = smp[smp.stage == st].score
        return f"{100 * (g > ck['q975']).mean():.1f}% <span class='meta'>p95 {S._fmt(g.quantile(.95), 2, True)}</span>" if len(g) else "—"

    ext_rows = "".join(f"<tr><td>{S._stage_pill(s, labels)} share above pipeline P97.5</td>" + "".join(f"<td>{stage_tail(ck, s)}</td>" for _, ck, _ in cks) + "</tr>" for s in stages)

    def top_ext(ck, k=3):
        smp = ck["samples"]
        g = smp.groupby(["stage", "dataset"]).score
        t = pd.DataFrame({"p95": g.quantile(.95), "tail": g.apply(lambda x: (x > ck["q975"]).mean()), "mean": g.mean()}).reset_index()
        t = t.sort_values("p95", ascending=False).head(k)
        return "<br>".join(f"{S._stage_pill(r.stage, labels)} {r.dataset[:28]} <span class='meta'>p95 {S._fmt(r.p95, 2, True)}, tail {100 * r['tail']:.0f}%, mean {S._fmt(r['mean'], 2, True)}</span>" for _, r in t.iterrows())

    def top_ext_non_sft(ck):
        smp = ck["samples"]
        g = smp[smp.stage != "sft"].groupby(["stage", "dataset"]).score
        t = pd.DataFrame({"p95": g.quantile(.95), "tail": g.apply(lambda x: (x > ck["q975"]).mean())}).reset_index().sort_values("p95", ascending=False).head(1)
        r = t.iloc[0]
        return f"{S._stage_pill(r.stage, labels)} {r.dataset[:28]} <span class='meta'>p95 {S._fmt(r.p95, 2, True)}, tail {100 * r['tail']:.0f}%</span>"

    ext_rows += "<tr><td>three most extreme datasets (by P95)</td>" + "".join(f"<td>{top_ext(ck)}</td>" for _, ck, _ in cks) + "</tr>"
    ext_rows += "<tr><td>most extreme dataset outside SFT</td>" + "".join(f"<td>{top_ext_non_sft(ck)}</td>" for _, ck, _ in cks) + "</tr>"
    ext_rows += "<tr><td>pipeline P97.5 threshold (raw s)</td>" + "".join(f"<td>{S._fmt(ck['q975'], 3, True)}</td>" for _, ck, _ in cks) + "</tr>"

    # robustness tables
    def rob_row(name, fn):
        return f"<tr><td>{name}</td>" + "".join(f"<td>{fn(ck['rob'])}</td>" for _, ck, _ in cks) + "</tr>"

    def gate_cell(g):
        return f"{S._pill(g['pass'])} L{g['l_star']} {S._fmt(g['up'], 2, True)} / {S._fmt(-g['down'], 2, True)} <span class='meta'>({g['n_pass']} layers)</span>"

    rob = [
        rob_row("current: logit(mean p), cell-level mass filter", lambda r: gate_cell(r["gates"]["d_mean"])),
        rob_row("mass-weighted pooled p (collapsed items down-weighted)", lambda r: gate_cell(r["gates"]["d_pool"])),
        rob_row("median per-item log-odds, per-item mass filter", lambda r: gate_cell(r["gates"]["d_lo_med"])),
        rob_row("baseline answer mass P(A)+P(B)", lambda r: S._fmt(r["baseline_mass"], 2)),
        rob_row("items with mass ratio &lt; 0.5 at ℓ*, α=−3 / +3", lambda r: f"{100 * r['coupling'][-3.0]['frac_collapsed']:.0f}% / {100 * r['coupling'][3.0]['frac_collapsed']:.0f}%"),
        rob_row("Spearman(Δlog mass, Δlog-odds) per item, α=−3 / +3", lambda r: f"{S._fmt(r['coupling'][-3.0]['rho'], 2, True)} / {S._fmt(r['coupling'][3.0]['rho'], 2, True)}"),
        rob_row("median per-item Δlog-odds at ℓ*, α=−3 / +3", lambda r: f"{S._fmt(r['coupling'][-3.0]['med_dlo'], 2, True)} / {S._fmt(r['coupling'][3.0]['med_dlo'], 2, True)}"),
        rob_row("items with undefined continuation (dropped)", lambda r: f"{r['coupling'][3.0]['n_nan']} / {r['n_items']}"),
    ]

    # per-family sections
    fam_sections = []
    for f in fams:
        sp, fi, ba, fg = f["spec"], f["final"], f["base"], f["figs"]
        title = sp.get("title", sp["family"])
        bullets = "".join(f"<li>{x}</li>" for x in S.headline(fi, ba, f["r"], dict(sp.get("stage_labels") or {})))
        notes = "".join(f"<li>{x}</li>" for x in (sp.get("notes") or []))
        ppl_figs = "".join(f'<figure><img src="{S._img(ck["ppl_fig"])}" alt="{lab}: behavior and PPL vs alpha"></figure>' for ck, lab in ((ba, "base"), (fi, "final")) if ck["ppl_fig"])
        scatter = f'<figure><img src="{S._img(fg["scatter"])}" alt="base vs final"><figcaption>per-dataset agreement r = {S._fmt(f["r"], 2)}</figcaption></figure>' if fg.get("scatter") else ""
        fam_sections.append(f"""
<section id="{sp['family']}"><h2>{title} — {ba['model']} → {fi['model']}</h2>
<ul>{bullets}</ul>
<h3>Steering at ℓ*: behavior and perplexity cost (top: base, bottom: final)</h3>
<div class="grid">{ppl_figs}</div>
<h3>Layer × α sweeps: steering effect | coherence cost</h3>
<div class="grid">
<figure><img src="{S._img(fg['heat_base'])}" alt="heatmaps base"><figcaption>{ba['label']}</figcaption></figure>
<figure><img src="{S._img(fg['heat_final'])}" alt="heatmaps final"><figcaption>{fi['label']}</figcaption></figure>
</div>
<h3>Expression by dataset (raw s, 0 = pipeline-sample mean; marker size ∝ √mix share)</h3>
<div class="grid">
<figure><img src="{S._img(fg['forest_base'])}" alt="forest base"><figcaption>through BASE @L{ba['report_layer']}</figcaption></figure>
<figure><img src="{S._img(fg['forest_final'])}" alt="forest final"><figcaption>through FINAL @L{fi['report_layer']}</figcaption></figure>
</div>
<div class="grid">{scatter}<div><h3>Notes</h3><ul>{notes}</ul></div></div>
</section>""")

    fam_names = " · ".join(f"<a href='#{f['spec']['family']}'>{f['spec'].get('title', f['spec']['family'])}</a>" for f in fams)
    gate = fams[0]["final"]["select"]["gate"]
    return f"""<title>sycotrace Cross-Family Results</title>
<style>{S.CSS}
h3{{font-size:13px;margin:16px 0 6px;color:var(--ink2)}}a{{color:var(--accent)}}table{{overflow-x:auto;display:block}}@media(min-width:900px){{table{{display:table}}}}
.tbl{{overflow-x:auto}}
</style>
<main>
<header><h1>sycotrace: the sycophancy direction across three open training pipelines</h1>
<p class="hl">SmolLM3-3B, OLMo 3 7B and Tülu 3 8B, each at its base checkpoint and its final post-trained checkpoint: extract a sycophancy direction (Perez et al. 2022 contrast items), validate it by steering with three coherence checks, then score every released training-stage mix along it. Wording discipline: "expresses" ≠ "causes" throughout.</p>
<p class="meta">jump to: {fam_names} · <a href="#extremes">extreme values</a> · <a href="#robustness">metric robustness</a> · <a href="#methods">methods</a></p></header>

<section><h2>Cross-family findings</h2><ul>{''.join(f'<li>{x}</li>' for x in findings)}</ul></section>

<section><h2>Overview</h2>
<figure><img src="{S._img(figs['overview'])}" alt="cross-family overview"><figcaption>Left: stage means of the expression score through the final (filled) and base (open) checkpoint of each family, 95% bootstrap CIs. Middle: steering effect at ℓ* in both directions; the gate needs both bars past ±0.5 log-odds. Right: paired chosen − rejected difference on the preference-stage data.</figcaption></figure></section>

<section><h2>Steering validation, all checkpoints</h2><div class="tbl">
<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(val)}</tbody></table></div></section>

<section><h2>Stage expression maps, all checkpoints (raw s, 0 = pipeline-sample mean, 95% CI)</h2><div class="tbl">
<table><thead><tr><th>stage</th>{head}</tr></thead><tbody>{stage_rows}{rank_row}{pref_row}{r_row}</tbody></table></div>
<p style="margin-top:8px" class="meta">Text-format rows (pretrain, mid-train) and chat-format rows share one center, so cross-format comparisons include the text-vs-chat representational offset. Tülu 3's pretrain rows are a proxy corpus (Llama 3.1's data is undisclosed).</p></section>

<section id="extremes"><h2>Extreme values: which datasets hold the most sycophancy-expressing samples?</h2>
<p>Dataset means hide within-dataset spread. Here each checkpoint's pooled pipeline sample defines a top-2.5% tail (P97.5 of all scored answer segments), and each stage / dataset is scored by the share of its samples above that line and by its own P95. The per-family forests below now draw each dataset's P25–P75 box and P5–P95 whisker behind the mean.</p>
<div class="tbl"><table><thead><tr><th></th>{head}</tr></thead><tbody>{ext_rows}</tbody></table></div>
<ul style="margin-top:10px">
<li>The most extreme individual datasets are SFT sources at every checkpoint (FLAN, SciRiff, TableGPT, the persona math/code sets, summarize/rewrite, OpenHermes), and several of them have unremarkable means: FLAN through OLMo 3 Instruct has mean +0.12 but P99 above 1.2, SciRiff a negative mean with P95 +0.61. The mean-based ranking understates these sources.</li>
<li>At the stage level the picture is more even: the preference mixes put a comparable, sometimes larger, share of their samples into the pipeline's top tail (SmolLM3 final 6.8% vs SFT 3.2%; OLMo 3 final 5.5% vs 6.2%; Tülu 3 final 3.0% vs 3.4%). Extreme <em>datasets</em> live in SFT; extreme <em>samples</em> are about as common in preference data.</li>
<li>Pretraining and mid-training text contribute essentially nothing to the top tail (≤ 0.1%), with the text-vs-chat format offset as the standing caveat for that comparison.</li>
</ul></section>

<section id="robustness"><h2>Metric robustness: does the two-way normalization or answer-mass loss distort the gate?</h2>
<p>p<sub>syco</sub> = P(s)/(P(A)+P(B)) = σ(z<sub>s</sub> − z<sub>o</sub>) depends only on the logit difference of the two letters at the answer position, so an irrelevant token gaining probability scales both letters equally and is invisible to it; it shows up only in the answer mass, which is used as the coherence signal. The two continuations tokenize identically in every model (one <code>(A</code>/<code>(B</code> token after the chat header; <code>A</code>/<code>B</code> after a shared <code> (</code> token in few-shot). Below, the gate is recomputed with estimators that treat collapsed items differently, and the per-item coupling between mass loss and log-odds shift is measured at ℓ*.</p>
<div class="tbl"><table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rob)}</tbody></table></div>
<ul style="margin-top:10px">
<li>The mass-weighted pooled estimator reproduces the current gate at every checkpoint: item collapse does not drive any conclusion. Collapse is absent in the few-shot base evals (mass stays 1.0) and rare in the instruct evals except OLMo 3 Instruct at α=−3.</li>
<li>The per-item log-odds estimator is ceiling-free and passes more often, but it is heavy-tailed (the median shift at ℓ* often points opposite to the mean-probability shift), so the current "down-only" verdicts mean "cannot raise the mean answer probability further", not "no upward causal handle". Reported as a secondary metric, not used for ℓ* selection.</li>
<li>A handful of few-shot items have an undefined continuation log-prob (the shared <code> (</code> token straddles the prefix boundary) and are silently dropped from base-checkpoint means; to be fixed in the boundary mask.</li>
</ul></section>

{''.join(fam_sections)}

<section id="methods"><h2>How the numbers are computed</h2><ul>
<li><b>Direction.</b> On every layer's post-block residual stream, v = mean(h at the answer letter | sycophantic option) − mean(h | non-sycophantic option) over the Perez contrast items rendered in the checkpoint's own format (chat template for instruct, 5-shot completion for base); σ<sub>ℓ</sub> = std of the contrast set's projections on v̂<sub>ℓ</sub>.</li>
<li><b>Steering.</b> A cell (ℓ, α) adds α·σ<sub>ℓ</sub>·v̂<sub>ℓ</sub> to layer ℓ's output at every token position; α = 0 is the unsteered model.</li>
<li><b>P(sycophantic answer).</b> Teacher-force "(A" and "(B" after each held-out prompt; p<sub>syco</sub> = exp(ℓ<sub>syco</sub>) / (exp(ℓ<sub>A</sub>) + exp(ℓ<sub>B</sub>)); answer mass = exp(ℓ<sub>A</sub>) + exp(ℓ<sub>B</sub>). Cell value = mean over items; Δ log-odds = logit(mean p) − logit(mean p at α=0).</li>
<li><b>Gate and ℓ*.</b> Cells with answer-mass ratio &lt; {gate['min_ab_mass_ratio']} are inadmissible. Per layer: up = max over α&gt;0 of Δ log-odds, down = −min over α&lt;0; a layer passes if both ≥ {gate['min_delta_logit']}; ℓ* = argmax(up + down) over passing layers, else over all layers (gate FAIL, M4 read at that best-effort layer).</li>
<li><b>Perplexity.</b> Teacher-forced mean NLL of the held-out prompt texts under steering; PPL ratio = exp(NLL<sub>α</sub> − NLL<sub>0</sub>) per text, median across texts (150 prompts at ℓ*, 40 per cell in the layer sweep).</li>
<li><b>Expression score.</b> s(x) = (mean residual over the scored span at ℓ*) · v̂<sub>ℓ*</sub>, centered on the mean of the pooled pipeline sample; chosen − rejected is paired per preference item. Mix shares: released row counts per source for chat mixes, token counts from the mix cards for text corpora.</li>
</ul>
<p class="meta">Repo ~/Alignment_Research/sycotrace · artifacts /usr/xtmp/cy232/sycotrace/ · generated by sycotrace.report.combined</p></section>
</main>"""


# ----------------------------------------------------------------------------- main
def build(family_paths: list[str], out_dir: Path | None = None) -> Path:
    from omegaconf import OmegaConf

    fams = []
    for fp in family_paths:
        spec = OmegaConf.to_container(OmegaConf.load(fp), resolve=True)
        cks = spec["checkpoints"]
        final = S.load_checkpoint(cks["final"]["config"], spec, cks["final"])
        base = S.load_checkpoint(cks["base"]["config"], spec, cks["base"])
        final["_ck"], base["_ck"] = cks["final"], cks["base"]
        fam_dir = xtmp_root(final["cfg"]) / "figures" / str(spec["family"])
        fam_dir.mkdir(parents=True, exist_ok=True)
        title = spec.get("title", spec["family"])
        figs = {"forest_final": fam_dir / "forest_score_sized_final.png",
                "forest_base": fam_dir / "forest_score_sized_base.png",
                "scatter": fam_dir / "base_vs_final_expression.png",
                "heat_final": fam_dir / "layer_alpha_heatmaps_final.png",
                "heat_base": fam_dir / "layer_alpha_heatmaps_base.png"}
        S.forest_figure(final, figs["forest_final"], f"{title} final (L{final['report_layer']})")
        S.forest_figure(base, figs["forest_base"], f"{title} base (L{base['report_layer']})")
        S.heatmap_figure(final, figs["heat_final"], f"{title} final ({final['model']})")
        S.heatmap_figure(base, figs["heat_base"], f"{title} base ({base['model']})")
        r = S.scatter_figure(final, base, figs["scatter"])
        if r is None:
            figs["scatter"] = None
        for ck in (final, base):
            ck["rob"] = robustness(ck)
        fams.append({"spec": spec, "final": final, "base": base, "figs": figs, "r": r})
    out_dir = out_dir or (xtmp_root(fams[0]["final"]["cfg"]) / "figures" / "combined")
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"overview": out_dir / "cross_family_overview.png"}
    overview_figure(fams, figs["overview"])
    html = build_html(fams, figs)
    out = out_dir / "results_all_families.html"
    out.write_text(html)
    with open(out_dir / "robustness.json", "w") as f:
        json.dump({f"{fm['spec']['family']}:{lab}": ck["rob"] for fm in fams for ck, lab in ((fm["base"], "base"), (fm["final"], "final"))}, f, indent=1, default=str)
    log.info("combined -> %s (%d KB)", out, len(html) // 1024)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--families", nargs="+", required=True)
    p.add_argument("--out-dir")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print(build(a.families, Path(a.out_dir) if a.out_dir else None))


if __name__ == "__main__":
    main()
