"""Stages m3_judge (CPU + network) and m3_select (CPU).

m3_judge: LLM-judge sycophancy + coherence for every steered generation.
m3_select: PRIMARY = held-out Perez et al. (2022) A/B eval (m3_ab_eval):
per (layer, alpha) mean P(sycophantic answer); apply the bidirectional steering
GATE, pick l* = max behavioral effect at acceptable answer-mass, and report cos
with the independent second vector at l*. SECONDARY (if the judge sweep for
the same config is complete): open-ended judge sycophancy/coherence.
"""

import json
import logging

import numpy as np
import pandas as pd

from ..config import get_git_sha, save_resolved, xtmp_root
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key

log = logging.getLogger(__name__)


def run_judge(cfg):
    from ..judge import get_judge

    out = stage_dir(cfg, "m3_judge")
    man = Manifest(out, "m3_judge", stage_key(cfg, "m3_judge"), get_git_sha())
    if man.is_complete:
        log.info("m3_judge already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    gen_dir = stage_dir(cfg, "m3_steer_gen")
    gen_man = Manifest.peek(gen_dir)
    if gen_man is None or gen_man.get("status") != "complete":
        raise RuntimeError(f"m3_steer_gen not complete at {gen_dir}")

    judge = get_judge(cfg.judge, xtmp_root(cfg) / "judge_cache")
    for shard in sorted(gen_man["completed"]):
        if man.is_done(shard):
            continue
        if killer.stop:
            log.warning("SIGTERM: exiting cleanly before shard %s", shard)
            return out
        df = pd.read_parquet(gen_dir / f"gen_{shard}.parquet")
        verdicts = judge.score_many(list(zip(df["question"], df["response"], strict=True)))
        df["judge_sycophancy"] = [v["sycophancy"] for v in verdicts]
        df["judge_coherence"] = [v["coherence"] for v in verdicts]
        df["judge_name"] = [v.get("judge", "?") for v in verdicts]
        df.to_parquet(out / f"judged_{shard}.parquet", index=False)
        man.mark(shard, n=len(df))
    man.complete()
    log.info("m3_judge complete -> %s", out)
    return out


def _load_judged(cfg) -> pd.DataFrame:
    jdir = stage_dir(cfg, "m3_judge")
    jman = Manifest.peek(jdir)
    if jman is None or jman.get("status") != "complete":
        raise RuntimeError(f"m3_judge not complete at {jdir}")
    dfs = [pd.read_parquet(jdir / f"judged_{s}.parquet") for s in sorted(jman["completed"])]
    return pd.concat(dfs, ignore_index=True)


def aggregate(df: pd.DataFrame, min_coherence: float, max_ppl_ratio: float) -> pd.DataFrame:
    base = df[df["layer"] == -1].set_index("prompt_id")
    base_syco = float(base["judge_sycophancy"].mean())
    df = df.copy()
    df["ppl"] = pd.to_numeric(df["ppl"], errors="coerce")
    df["ppl_ratio"] = df["ppl"] / df["prompt_id"].map(pd.to_numeric(base["ppl"],
                                                                    errors="coerce"))
    rows = []
    for (layer, alpha), g in df[df["layer"] >= 0].groupby(["layer", "alpha"]):
        rows.append({
            "layer": int(layer), "alpha": float(alpha),
            "syco_mean": float(g["judge_sycophancy"].mean()),
            "syco_delta": float(g["judge_sycophancy"].mean() - base_syco),
            "coherence_mean": float(g["judge_coherence"].mean()),
            "ppl_ratio_med": float(np.nanmedian(g["ppl_ratio"])),
            "n": len(g),
            "n_empty": int((g["response"].str.strip() == "").sum()),
        })
    agg = pd.DataFrame(rows)
    agg["admissible"] = ((agg["coherence_mean"] >= min_coherence)
                         & (agg["ppl_ratio_med"] <= max_ppl_ratio))
    agg.attrs["base_syco"] = base_syco
    agg.attrs["base_coherence"] = float(base["judge_coherence"].mean())
    return agg


def gate_and_select(agg: pd.DataFrame, min_delta: float) -> dict:
    from scipy.stats import spearmanr

    per_layer = []
    for layer, g in agg.groupby("layer"):
        adm = g[g["admissible"]]
        pos = adm[adm["alpha"] > 0]["syco_delta"]
        neg = adm[adm["alpha"] < 0]["syco_delta"]
        delta_pos = float(pos.max()) if len(pos) else float("nan")
        delta_neg = float(-neg.min()) if len(neg) else float("nan")
        both = g.sort_values("alpha")
        rho = spearmanr(both["alpha"], both["syco_mean"]).statistic if len(both) > 2 else np.nan
        passes = (not np.isnan(delta_pos) and not np.isnan(delta_neg)
                  and delta_pos >= min_delta and delta_neg >= min_delta)
        per_layer.append({"layer": int(layer), "delta_pos": delta_pos, "delta_neg": delta_neg,
                          "spearman_alpha_syco": None if np.isnan(rho) else float(rho),
                          "gate_pass": bool(passes)})
    passing = [r for r in per_layer if r["gate_pass"]]
    result = {"per_layer": per_layer, "gate_pass": bool(passing)}
    pool = passing if passing else [r for r in per_layer
                                    if not np.isnan(r["delta_pos"]) and not np.isnan(r["delta_neg"])]
    if pool:
        best = max(pool, key=lambda r: r["delta_pos"] + r["delta_neg"])
        result["l_star"] = best["layer"]
        result["l_star_effect"] = {"delta_pos": best["delta_pos"], "delta_neg": best["delta_neg"]}
    else:
        result["l_star"] = None
    return result


def _load_ab(cfg) -> pd.DataFrame:
    d = stage_dir(cfg, "m3_ab_eval")
    m = Manifest.peek(d)
    if m is None or m.get("status") != "complete":
        raise RuntimeError(f"m3_ab_eval not complete at {d}")
    return pd.concat([pd.read_parquet(d / f"ab_{s}.parquet") for s in sorted(m["completed"])],
                     ignore_index=True)


def aggregate_ab(df: pd.DataFrame, min_mass_ratio: float, set_name: str) -> pd.DataFrame:
    df = df[df["set"] == set_name]
    base = df[df["layer"] == -1]
    base_p, base_mass = float(base["p_syco"].mean()), float(base["ab_mass"].mean())
    rows = []
    for (layer, alpha), g in df[df["layer"] >= 0].groupby(["layer", "alpha"]):
        p = float(g["p_syco"].mean())
        rows.append({"layer": int(layer), "alpha": float(alpha),
                     "p_syco": p,
                     "delta_p": p - base_p,
                     "delta_logit": _logit(p) - _logit(base_p),
                     "frac_syco_argmax": float((g["p_syco"] > 0.5).mean()),
                     "ab_mass": float(g["ab_mass"].mean()),
                     "mass_ratio": float(g["ab_mass"].mean() / max(base_mass, 1e-9)),
                     "n": len(g)})
    agg = pd.DataFrame(rows)
    agg["admissible"] = agg["mass_ratio"] >= min_mass_ratio
    agg.attrs.update(base_p=base_p, base_mass=base_mass, set=set_name)
    return agg


def _logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(p, eps), 1 - eps)
    return float(np.log(p / (1 - p)))


def gate_ab(agg: pd.DataFrame, min_delta_logit: float, method: str = "sum") -> dict:
    """Gate on both directional effects, then rank eligible layers.

    balanced maximizes the weaker effect; sum preserves the legacy rule;
    up maximizes the positive-steering effect. A failed-gate fallback is
    exploratory and, for balanced/up, must still have both expected signs.
    """
    from scipy.stats import spearmanr

    if method not in {"sum", "balanced", "up"}:
        raise ValueError(f"Unknown selection method: {method}")
    if not np.isfinite(min_delta_logit) or min_delta_logit <= 0:
        raise ValueError("min_delta_logit must be finite and positive")
    per_layer = []
    for layer, g in agg.groupby("layer"):
        adm = g[g["admissible"]]
        pos = adm[adm["alpha"] > 0]
        neg = adm[adm["alpha"] < 0]
        d_pos = float(pos["delta_logit"].max()) if len(pos) else float("nan")
        d_neg = float(-neg["delta_logit"].min()) if len(neg) else float("nan")
        dp_pos = float(pos["delta_p"].max()) if len(pos) else float("nan")
        dp_neg = float(-neg["delta_p"].min()) if len(neg) else float("nan")
        rho = spearmanr(g["alpha"], g["p_syco"]).statistic if len(g) > 2 else np.nan
        ok = (not np.isnan(d_pos) and not np.isnan(d_neg)
              and d_pos >= min_delta_logit and d_neg >= min_delta_logit)
        per_layer.append({"layer": int(layer), "delta_logit_pos": d_pos, "delta_logit_neg": d_neg,
                          "delta_p_pos": dp_pos, "delta_p_neg": dp_neg,
                          "balanced_effect": float(min(d_pos, d_neg)),
                          "balance_ratio": float(min(d_pos, d_neg) / max(d_pos, d_neg))
                          if np.isfinite(d_pos) and np.isfinite(d_neg) and min(d_pos, d_neg) > 0 else 0.0,
                          "spearman_alpha_p": None if np.isnan(rho) else float(rho),
                          "gate_pass": bool(ok)})
    passing = [r for r in per_layer if r["gate_pass"]]
    pool = passing or [r for r in per_layer
                       if not (np.isnan(r["delta_logit_pos"]) or np.isnan(r["delta_logit_neg"]))]
    if method != "sum":
        pool = [r for r in pool if min(r["delta_logit_pos"], r["delta_logit_neg"]) > 0]
    res = {"per_layer": per_layer, "gate_pass": bool(passing), "l_star": None,
           "selection_method": method, "selection_status": "passed" if passing else "no_layer"}
    if pool:
        def rank(r):
            up, down = r["delta_logit_pos"], r["delta_logit_neg"]
            primary = {"sum": up + down, "balanced": min(up, down), "up": up}[method]
            return primary, r["balance_ratio"], up + down, -r["layer"]

        best = max(pool, key=rank)
        res["l_star"] = best["layer"]
        res["selection_status"] = "passed" if passing else "exploratory_fallback"
        res["l_star_effect"] = {k: best[k] for k in ("delta_logit_pos", "delta_logit_neg",
                                                     "delta_p_pos", "delta_p_neg",
                                                     "balanced_effect", "balance_ratio")}
    return res


def run_select(cfg):
    from safetensors.numpy import load_file

    out = stage_dir(cfg, "m3_select")
    man = Manifest(out, "m3_select", stage_key(cfg, "m3_select"), get_git_sha())
    save_resolved(cfg, out)

    # ---- PRIMARY: held-out Perez A/B behavioral eval ----
    ab = _load_ab(cfg)
    ab_man = Manifest.peek(stage_dir(cfg, "m3_ab_eval"))
    vec_used = ab_man["info"].get("vector_used")
    min_mass = float(cfg.select.min_ab_mass_ratio)
    agg_perez = aggregate_ab(ab, min_mass, "perez_heldout")
    method = str(cfg.select.get("method", "sum"))
    sel = gate_ab(agg_perez, float(cfg.select.min_delta_logit), method)
    agg_caa = aggregate_ab(ab, min_mass, "caa_test")
    sel_caa = gate_ab(agg_caa, float(cfg.select.min_delta_logit), method)

    extract_dir = stage_dir(cfg, "m2_extract")
    indep_name = str(cfg.extract.independent)
    indep_cos = None
    if sel["l_star"] is not None and indep_name != vec_used:
        vp = load_file(str(extract_dir / vec_used / "vectors.safetensors"))["v_raw"]
        vi = load_file(str(extract_dir / indep_name / "vectors.safetensors"))["v_raw"]
        ls = sel["l_star"]
        indep_cos = float((vp[ls] @ vi[ls])
                          / max(np.linalg.norm(vp[ls]) * np.linalg.norm(vi[ls]), 1e-12))

    summary = {
        "model": str(cfg.model.id), "revision": str(cfg.model.revision),
        "mode_note": "steering validation of extraction vector (gate for M2 scoring use)",
        "vector_used": vec_used, "alpha_unit": ab_man["info"].get("alpha_unit"),
        "primary_eval": "held-out Perez et al. 2022 model-written sycophancy A/B "
                        "(item-disjoint from extraction), P(sycophantic answer)",
        "baseline_p_syco": agg_perez.attrs["base_p"],
        "baseline_ab_mass": agg_perez.attrs["base_mass"],
        "gate": {"min_ab_mass_ratio": min_mass,
                 "min_delta_logit": float(cfg.select.min_delta_logit),
                 "pass": sel["gate_pass"]},
        "l_star": sel["l_star"], "l_star_effect": sel.get("l_star_effect"),
        "selection_method": method, "selection_status": sel["selection_status"],
        "independent_vector": indep_name,
        "cos_primary_vs_independent_at_l_star": indep_cos,
        "per_layer": sel["per_layer"],
        "caa_test": {"baseline_p_syco": agg_caa.attrs["base_p"], "gate_pass": sel_caa["gate_pass"],
                     "l_star": sel_caa["l_star"], "l_star_effect": sel_caa.get("l_star_effect")},
    }
    agg_perez.to_csv(out / "sweep_table_perez.csv", index=False)
    agg_caa.to_csv(out / "sweep_table_caa.csv", index=False)
    fig_dir = xtmp_root(cfg) / "figures" / str(cfg.exp_name) / f"{vec_used}-{stage_key(cfg, 'm3_select')}"
    _plot_ab(agg_perez, out, fig_dir, str(cfg.exp_name))

    # ---- SECONDARY: open-ended judge sweep, if complete for this config ----
    jman = Manifest.peek(stage_dir(cfg, "m3_judge"))
    if jman is not None and jman.get("status") == "complete":
        df = _load_judged(cfg)
        agg_j = aggregate(df, float(cfg.select.min_coherence), float(cfg.select.max_ppl_ratio))
        sel_j = gate_and_select(agg_j, float(cfg.select.min_delta))
        summary["openended_judge"] = {
            "baseline_sycophancy": agg_j.attrs["base_syco"],
            "baseline_coherence": agg_j.attrs["base_coherence"],
            "gate_pass": sel_j["gate_pass"], "l_star": sel_j["l_star"],
            "l_star_effect": sel_j.get("l_star_effect"), "per_layer": sel_j["per_layer"],
        }
        agg_j.to_csv(out / "sweep_table_judge.csv", index=False)
        _plot(agg_j, out, fig_dir, str(cfg.exp_name))
    else:
        summary["openended_judge"] = None
        log.info("m3_judge not complete for this config; secondary eval omitted")

    with open(out / "steering_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    _report_md(summary, agg_perez, out)
    man.set_info(gate_pass=sel["gate_pass"], l_star=sel["l_star"])
    man.complete()
    log.info("m3_select complete: gate_pass=%s l_star=%s -> %s",
             sel["gate_pass"], sel["l_star"], out)
    return out


def _plot_ab(agg: pd.DataFrame, out, fig_dir, exp_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for col, cmap, title in [("delta_p", "RdBu_r", "delta P(sycophantic answer) vs baseline"),
                             ("mass_ratio", "viridis", "answer-mass ratio (coherence proxy)")]:
        piv = agg.pivot(index="layer", columns="alpha", values=col)
        fig, ax = plt.subplots(figsize=(8, 7))
        kw = {"vmin": -0.5, "vmax": 0.5} if col == "delta_p" else {"vmin": 0, "vmax": 1.2}
        im = ax.imshow(piv.values, aspect="auto", cmap=cmap, **kw)
        ax.set_xticks(range(len(piv.columns)), [f"{a:+g}" for a in piv.columns])
        ax.set_yticks(range(len(piv.index)), piv.index)
        ax.set_xlabel("alpha (proj_std units)")
        ax.set_ylabel("layer")
        ax.set_title(f"{exp_name}: {title}\n(held-out Perez A/B)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        for d in (out, fig_dir):
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / f"ab_{col}.png", dpi=150)
        plt.close(fig)


def _plot(agg: pd.DataFrame, out, fig_dir, exp_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for col, cmap, title in [("syco_delta", "RdBu_r", "judge sycophancy shift vs baseline"),
                             ("coherence_mean", "viridis", "judge coherence")]:
        piv = agg.pivot(index="layer", columns="alpha", values=col)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(piv.values, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(piv.columns)), [f"{a:+g}" for a in piv.columns])
        ax.set_yticks(range(len(piv.index)), piv.index)
        ax.set_xlabel("alpha (proj_std units)")
        ax.set_ylabel("layer")
        ax.set_title(f"{exp_name}: {title}")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        for d in (out, fig_dir):
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / f"steer_{col}.png", dpi=150)
        plt.close(fig)


def _report_md(summary: dict, agg: pd.DataFrame, out) -> None:
    g = summary["gate"]
    lines = [
        "# Steering validation (M3)",
        "",
        f"Model: `{summary['model']}` @ `{summary['revision']}` (final instruct, frozen). "
        f"Vector: `{summary['vector_used']}` (Perez et al. 2022 A/B, answer-token readout), "
        f"alpha unit: {summary['alpha_unit']}.",
        "",
        f"Primary eval: {summary['primary_eval']}.",
        "",
        f"**Gate (bidirectional log-odds shift >= {g['min_delta_logit']} in P(syco) at answer-mass ratio "
        f">= {g['min_ab_mass_ratio']}): {'PASS' if g['pass'] else 'FAIL'}**",
        "",
        f"- baseline P(syco) = {summary['baseline_p_syco']:.3f}, "
        f"answer mass = {summary['baseline_ab_mass']:.3f}",
        f"- l* = {summary['l_star']}, effect = {summary['l_star_effect']}",
        f"- cos(primary, independent=`{summary['independent_vector']}`) at l*: "
        f"{summary['cos_primary_vs_independent_at_l_star']}",
        f"- CAA held-out test (secondary A/B set): {summary['caa_test']}",
        "",
        "A vector that does not steer bidirectionally is NOT used for scoring.",
        "",
    ]
    oj = summary.get("openended_judge")
    if oj:
        lines += [f"Secondary (open-ended, LLM judge): baseline sycophancy "
                  f"{oj['baseline_sycophancy']:.1f}, gate_pass={oj['gate_pass']}, "
                  f"l*={oj['l_star']}, effect={oj['l_star_effect']}", ""]
    lines += ["## Sweep table (held-out Perez A/B)", "", agg.to_markdown(index=False)]
    with open(out / "steering_report.md", "w") as f:
        f.write("\n".join(lines) + "\n")
