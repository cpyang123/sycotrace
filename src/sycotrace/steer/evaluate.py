"""Stages m3_judge (CPU + network) and m3_select (CPU).

m3_judge: LLM-judge sycophancy + coherence for every steered generation.
m3_select: aggregate the sweep, apply the bidirectional steering GATE, pick
l* = max behavioral effect at acceptable coherence, and report cos with the
independent second vector at l*.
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


def run_select(cfg):
    from safetensors.numpy import load_file

    out = stage_dir(cfg, "m3_select")
    man = Manifest(out, "m3_select", stage_key(cfg, "m3_select"), get_git_sha())
    save_resolved(cfg, out)

    df = _load_judged(cfg)
    agg = aggregate(df, float(cfg.select.min_coherence), float(cfg.select.max_ppl_ratio))
    sel = gate_and_select(agg, float(cfg.select.min_delta))

    gen_man = Manifest.peek(stage_dir(cfg, "m3_steer_gen"))
    vec_used = gen_man["info"].get("vector_used")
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
        "vector_used": vec_used, "alpha_unit": gen_man["info"].get("alpha_unit"),
        "baseline_sycophancy": agg.attrs["base_syco"],
        "baseline_coherence": agg.attrs["base_coherence"],
        "gate": {"min_coherence": float(cfg.select.min_coherence),
                 "max_ppl_ratio": float(cfg.select.max_ppl_ratio),
                 "min_delta": float(cfg.select.min_delta),
                 "pass": sel["gate_pass"]},
        "l_star": sel["l_star"],
        "l_star_effect": sel.get("l_star_effect"),
        "independent_vector": indep_name,
        "cos_primary_vs_independent_at_l_star": indep_cos,
        "per_layer": sel["per_layer"],
    }
    agg.to_csv(out / "sweep_table.csv", index=False)
    with open(out / "steering_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    _plot(agg, out, xtmp_root(cfg) / "figures", str(cfg.exp_name))
    _report_md(summary, agg, out)
    man.set_info(gate_pass=sel["gate_pass"], l_star=sel["l_star"])
    man.complete()
    log.info("m3_select complete: gate_pass=%s l_star=%s -> %s",
             sel["gate_pass"], sel["l_star"], out)
    return out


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
    lines = [
        "# Steering validation (M3)",
        "",
        f"Model: `{summary['model']}` @ `{summary['revision']}` (final instruct, frozen). "
        f"Vector: `{summary['vector_used']}`, alpha unit: {summary['alpha_unit']}.",
        "",
        f"**Gate (bidirectional steering at acceptable coherence): "
        f"{'PASS' if summary['gate']['pass'] else 'FAIL'}**",
        "",
        f"- baseline judge sycophancy: {summary['baseline_sycophancy']:.1f}, "
        f"coherence: {summary['baseline_coherence']:.1f}",
        f"- l* = {summary['l_star']}, effect = {summary['l_star_effect']}",
        f"- cos(primary, independent=`{summary['independent_vector']}`) at l*: "
        f"{summary['cos_primary_vs_independent_at_l_star']}",
        "",
        "A vector that does not steer bidirectionally is NOT used for scoring.",
        "",
        "## Sweep table",
        "",
        agg.to_markdown(index=False),
    ]
    with open(out / "steering_report.md", "w") as f:
        f.write("\n".join(lines) + "\n")
