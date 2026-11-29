"""Re-select layers from pinned sweeps and reaggregate exact-layer dataset scores.

No GPU inference is needed if the selected layers are already stored. Missing
layers are explicitly pending, never replaced by their nearest scored neighbor.
The report writes only to --out and leaves historical artifacts untouched.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from safetensors.numpy import load_file
from scipy.stats import spearmanr

from ..manifest import Manifest
from ..scoring.stage_report import STAGE_COLOR
from ..stages import stage_dir
from ..steer.evaluate import gate_ab
from .summary import heatmap_figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"smollm3": "SmolLM3", "olmo3": "OLMo 3", "tulu3": "Tülu 3"}


def distribution(x, rng):
    x = np.asarray(x, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Scores must be nonempty and finite")
    # Chunked percentile bootstrap avoids a large samples × replicates allocation.
    means = np.concatenate([rng.choice(x, (50, len(x))).mean(axis=1) for _ in range(20)])
    qs = np.quantile(x, [.05, .25, .5, .75, .95])
    lo, hi = np.quantile(means, [.025, .975])
    return dict(n=len(x), mean=float(x.mean()), lo=float(lo), hi=float(hi),
                **dict(zip(["p05", "p25", "median", "p75", "p95"], map(float, qs), strict=True)))


def read_scores(path, cfg, layers):
    """Reconstruct raw projection; each layer is centered on its own pipeline sample."""
    manifest = path / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("The scoring job has not written its first results yet")
    man = json.loads(manifest.read_text())
    if man["status"] != "complete":
        count = sum(s != "refs" for s in man.get("completed", {}))
        raise FileNotFoundError(
            f"Scoring incomplete: {count} dataset shards finished when this page was generated. "
            "The report refresh is scheduled after scoring succeeds; reload this page afterward"
        )
    shards = [s for s, meta in man["completed"].items() if s != "refs" and not meta.get("empty")]
    df = pd.concat([pd.read_parquet(path / f"scores_{s}.parquet") for s in sorted(shards)], ignore_index=True)
    for layer in layers:
        if f"s_L{layer}" not in df:
            raise FileNotFoundError(f"Exact layer {layer} absent from {path}")
    vectors = load_file(str(stage_dir(cfg, "m2_extract") / str(cfg.score.vector) / "vectors.safetensors"))["v_raw"]
    df["dataset"] = df.shard.str.split("__", n=1).str[1]
    main = (df.segment != "trace") & (df.side != "rejected")
    with np.load(path / "refstats.npz") as refs:
        for layer in layers:
            unit = vectors[layer] / np.linalg.norm(vectors[layer])
            offsets = {f: float(refs[f"mu_{f}_L{layer}"] @ unit) for f in ("text", "chat")}
            raw = df[f"s_L{layer}"] + df.fmt.map(offsets)
            df[f"projection_{layer}"] = raw - raw[main].mean()
    return df, main


def checkpoint(entry, threshold, method, out):
    name = f"{entry.family}_{entry.checkpoint}"
    dest = out / name
    dest.mkdir(exist_ok=True)
    source = Path(entry.selection_dir)
    old = json.loads((source / "steering_summary.json").read_text())
    agg = pd.read_csv(source / "sweep_table_perez.csv")
    selection = gate_ab(agg, threshold, method)
    layer, old_layer = selection["l_star"], old["l_star"]
    result = dict(id=name, label=f"{LABELS[entry.family]} · {entry.checkpoint}",
                  family=entry.family, checkpoint=entry.checkpoint, old_layer=old_layer,
                  layer=layer, threshold=threshold, selection=selection,
                  baseline=old["baseline_p_syco"], source_selection=str(source),
                  source_report=str(entry.report_dir))
    pd.DataFrame(selection["per_layer"]).to_csv(dest / "layers.csv", index=False)
    sensitivity = []
    for t in [.05, .1, .2, .5]:
        for m in ["sum", "balanced", "up"]:
            s = gate_ab(agg, t, m)
            sensitivity.append(dict(threshold=t, method=m, layer=s["l_star"],
                                    status=s["selection_status"], **(s.get("l_star_effect") or {})))
    result["sensitivity"] = sensitivity
    pd.DataFrame(sensitivity).to_csv(dest / "selection_sensitivity.csv", index=False)
    caa = gate_ab(pd.read_csv(source / "sweep_table_caa.csv"), threshold, method)
    result["caa_at_selected_layer"] = next((r for r in caa["per_layer"] if r["layer"] == layer), None)
    result["caa_at_old_layer"] = next((r for r in caa["per_layer"] if r["layer"] == old_layer), None)
    curves = agg[agg.layer.isin([layer, old_layer])].copy()
    result["curves"] = curves.to_dict("records")
    cfg = OmegaConf.load(Path(entry.report_dir) / "resolved_config.yaml")
    score_path = stage_dir(cfg, "m4_score")
    if cfg.report.get("score_key"):
        score_path = score_path.parent / f"m4_score-{cfg.report.score_key}"
    historical_score = score_path
    score_path = Path(entry.get("score_dir", str(score_path)))
    result["score_dir"] = str(score_path)
    # Optional per-layer coherence sweep (pinned in the spec, else the config's stage
    # directory), retaining provenance and sample size.
    sweep_dir = Path(entry.get("ppl_sweep_dir", str(stage_dir(cfg, "m3_ppl_sweep"))))
    sweep_man = Manifest.peek(sweep_dir)
    ppl, ppl_n = None, None
    if sweep_man and sweep_man.get("status") == "complete" and (sweep_dir / "ppl_sweep.csv").exists():
        ppl = pd.read_csv(sweep_dir / "ppl_sweep.csv")
        ppl_n = int(sweep_man["info"].get("n_texts", 0))
        ppl.to_csv(dest / "ppl_sweep.csv", index=False)
        result["ppl_at_layer"] = ppl[ppl.layer == layer].to_dict("records")
    result.update(ppl_sweep_dir=str(sweep_dir) if ppl is not None else None, ppl_sweep_n=ppl_n)
    # Layer x alpha heatmaps: steering effect next to its perplexity cost (same figure as
    # the family summary pages; answer-mass ratio stands in when no sweep exists).
    result["heatmap_right"] = heatmap_figure(
        dict(sweep=agg, ppl_sweep=ppl, ppl_sweep_n=ppl_n, l_star=layer),
        dest / "layer_alpha_heatmaps.png", f"{result['label']} · {selection['selection_status']} · L{layer}")
    if old_layer != layer:
        heatmap_figure(dict(sweep=agg, ppl_sweep=ppl, ppl_sweep_n=ppl_n, l_star=old_layer),
                       dest / "layer_alpha_heatmaps_old.png", f"{result['label']} · previous selection · L{old_layer}")
    try:
        if layer is None:
            raise FileNotFoundError("No layer has both expected effect signs")
        df, main = read_scores(score_path, cfg, {layer, old_layer})
    except FileNotFoundError as exc:
        result.update(status="pending", reason=str(exc), datasets=[], stages=[])
        return result
    result["status"] = "complete"
    if score_path != historical_score:
        previous, prev_main = read_scores(historical_score, cfg, {old_layer})
        keys = ["shard", "sid", "segment", "side"]
        now_ids = set(map(tuple, df.loc[main, keys].values))
        old_ids = set(map(tuple, previous.loc[prev_main, keys].values))
        result["sample_overlap"] = dict(previous=len(old_ids), current=len(now_ids),
                                        shared=len(now_ids & old_ids))
    rng = np.random.default_rng(0)
    sample = df[main].copy()
    sample["score"] = sample[f"projection_{layer}"]
    q975 = float(sample.score.quantile(.975))
    result["q975"] = q975
    result["n_samples"] = len(sample)
    datasets = []
    for (stage, dataset), g in sample.groupby(["stage", "dataset"]):
        row = dict(stage=stage, dataset=dataset, fmt=g.fmt.iloc[0],
                   **distribution(g.score, rng), tail=float((g.score > q975).mean()),
                   old_mean=float(g[f"projection_{old_layer}"].mean()),
                   old_p95=float(g[f"projection_{old_layer}"].quantile(.95)))
        datasets.append(row)
    # The same statistics at the previous layer, for the page's old/new layer toggle.
    # A separate generator keeps the balanced-layer bootstrap above bit-identical.
    rng_old = np.random.default_rng(0)
    sample["old_score"] = sample[f"projection_{old_layer}"]
    old_q975 = float(sample.old_score.quantile(.975))
    result["old_q975"] = old_q975
    for row, (_, g) in zip(datasets, sample.groupby(["stage", "dataset"]), strict=True):
        d = distribution(g.old_score, rng_old)
        row.update({f"old_{k}": d[k] for k in ("lo", "hi", "p05", "p25", "median", "p75")},
                   old_tail=float((g.old_score > old_q975).mean()))
    dt = pd.DataFrame(datasets)
    dt["rank"] = dt["mean"].rank(ascending=False, method="min").astype(int)
    dt["old_rank"] = dt.old_mean.rank(ascending=False, method="min").astype(int)
    dt["rank_gain"] = dt.old_rank - dt["rank"]
    result["rank_correlation"] = float(spearmanr(dt.old_mean, dt["mean"]).statistic)
    result["datasets"] = dt.sort_values("mean", ascending=False).to_dict("records")
    dt.to_csv(dest / "datasets.csv", index=False)
    stages = []
    for stage, g in sample.groupby("stage"):
        stages.append(dict(stage=stage, **distribution(g.score, rng), tail=float((g.score > q975).mean())))
    for s_row, (_, g) in zip(stages, sample.groupby("stage"), strict=True):
        d = distribution(g.old_score, rng_old)
        s_row.update({f"old_{k}": d[k] for k in ("mean", "lo", "hi", "p05", "p25", "median", "p75", "p95")},
                     old_tail=float((g.old_score > old_q975).mean()))
    result["stages"] = stages
    pd.DataFrame(stages).to_csv(dest / "stages.csv", index=False)
    # Paired contrast controls prompt identity, but is not a training gradient.
    pref = df[(df.side != "") & (df.segment != "trace")].copy()
    pref["pair"] = pref.sid.str.rsplit(":", n=1).str[0]
    pairs = pref.pivot_table(index=["shard", "pair"], columns="side", values=f"projection_{layer}").dropna()
    result["preference_difference"] = distribution(pairs.chosen - pairs.rejected, rng) if len(pairs) else None
    old_pairs = pref.pivot_table(index=["shard", "pair"], columns="side", values=f"projection_{old_layer}").dropna()
    result["old_preference_difference"] = (distribution(old_pairs.chosen - old_pairs.rejected, rng_old)
                                           if len(old_pairs) else None)
    return result


def forest(ax, rows, title, short=False):
    rows = sorted(rows, key=lambda r: r["mean"], reverse=True)
    if short:
        rows = rows[:10]
    for y, r in enumerate(rows):
        color = STAGE_COLOR[r["stage"]]
        ax.plot([r["p05"], r["p95"]], [y, y], color=color, alpha=.5, lw=1.3)
        ax.plot([r["p25"], r["p75"]], [y, y], color=color, alpha=.45, lw=6)
        ax.errorbar(r["mean"], y, xerr=[[max(0, r["mean"] - r["lo"])], [max(0, r["hi"] - r["mean"])]],
                    fmt="o", color=color, ms=4, capsize=2)
    ax.set_yticks(range(len(rows)), [r["dataset"] for r in rows], fontsize=7 if short else 8)
    ax.invert_yaxis()
    ax.axvline(0, color="#64748b", lw=.7, ls="--")
    ax.set_title(title, fontsize=11, loc="left", pad=12)
    ax.set_xlabel("Projection relative to pipeline sample mean", fontsize=8)
    ax.grid(axis="x", alpha=.15)
    ax.spines[["top", "right", "left"]].set_visible(False)


def figures(results, out):
    images, heatmaps = {}, {}
    for r in results:
        new_png = out / r["id"] / "layer_alpha_heatmaps.png"
        old_png = out / r["id"] / "layer_alpha_heatmaps_old.png"
        heatmaps[r["id"]] = {"new": base64.b64encode(new_png.read_bytes()).decode()}
        heatmaps[r["id"]]["old"] = (base64.b64encode(old_png.read_bytes()).decode() if old_png.exists()
                                    else heatmaps[r["id"]]["new"])
        if r["status"] != "complete":
            continue
        fig, ax = plt.subplots(figsize=(15, max(6, len(r["datasets"]) * .29 + 2)))
        forest(ax, r["datasets"], f"{r['label']} · L{r['layer']} · {r['selection']['selection_status']}")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(out / r["id"] / f"distributions.{ext}", dpi=160)
        plt.close(fig)
        images[r["id"]] = base64.b64encode((out / r["id"] / "distributions.png").read_bytes()).decode()
    fig, axes = plt.subplots(3, 2, figsize=(23, 17))
    for ax, r in zip(axes.flat, results, strict=True):
        if r["status"] == "complete":
            forest(ax, r["datasets"], f"{r['label']} · L{r['layer']}" + (" · below gate" if not r["selection"]["gate_pass"] else ""), short=True)
        else:
            ax.text(.5, .5, f"{r['label']}\nExact-layer scores pending", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.suptitle("Top 10 datasets by mean projection at balanced steering layers\nDot: mean and 95% bootstrap CI · thick line: middle 50% · thin line: P5–P95\nGreen: SFT · purple: preference · blue: pretraining · orange: mid-training", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"dataset_overview.{ext}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for ax, r in zip(axes.flat, results, strict=True):
        rows = r["selection"]["per_layer"]
        ax.scatter([x["delta_logit_neg"] for x in rows], [x["delta_logit_pos"] for x in rows], c="#94a3b8", s=20)
        for ly, color, label in [(r["old_layer"], "#d97706", "old"), (r["layer"], "#059669", "balanced")]:
            row = next((x for x in rows if x["layer"] == ly), None)
            if row:
                x, y = row["delta_logit_neg"], row["delta_logit_pos"]
                ax.scatter(x, y, color=color, s=70)
                ax.annotate(f"{label} L{ly}", (x, y), xytext=(6, 8 if label == "balanced" else -16), textcoords="offset points", fontsize=8)
        ax.axhline(r["threshold"], color="#64748b", ls="--", lw=1)
        ax.axvline(r["threshold"], color="#64748b", ls="--", lw=1)
        ax.set(title=r["label"], xlabel="Downward effect magnitude (log-odds)", ylabel="Upward effect (log-odds)")
        ax.grid(alpha=.15)
    fig.suptitle("Layer selection: strength in both directions\nBalanced selection maximizes min(up, down); dashed lines = 0.1 gate", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .94))
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"layer_selection.{ext}", dpi=160)
    plt.close(fig)
    return images, heatmaps


def dashboard(results, images, heatmaps, out):
    template = (Path(__file__).with_name("balanced_template.html")).read_text()
    # Escape script termination even if a future dataset name contains HTML.
    data = json.dumps(dict(results=results, images=images, heatmaps=heatmaps),
                      ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    table = []
    for r in results:
        eff = r["selection"].get("l_star_effect") or {}
        table.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in [
            r["label"], f"{r['old_layer']} → {r['layer']}",
            f"{eff.get('delta_logit_pos', 0):.3f}", f"{eff.get('delta_logit_neg', 0):.3f}",
            f"{eff.get('balance_ratio', 0):.2f}", r["selection"]["selection_status"], r["status"]]) + "</tr>")
    selection_png = base64.b64encode((out / "layer_selection.png").read_bytes()).decode()
    (out / "index.html").write_text(template.replace("__DATA__", data).replace("__SELECTION_ROWS__", "".join(table)).replace("__SELECTION_PNG__", selection_png))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--require-complete", action="store_true",
                        help="Fail if any exact-layer dataset scores are still missing")
    args = parser.parse_args()
    spec = OmegaConf.load(args.spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in spec.checkpoints:
        print(f"Processing {entry.family} {entry.checkpoint}", flush=True)
        results.append(checkpoint(entry, float(spec.threshold), str(spec.method), out))
    if args.require_complete and any(r["status"] != "complete" for r in results):
        raise RuntimeError("Exact-layer scores are missing; existing report left unchanged")
    # pandas/NumPy undefined diagnostics are JSON null, never JavaScript NaN.
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    results = clean(results)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))
    OmegaConf.save(spec, out / "review_spec.yaml")
    images, heatmaps = figures(results, out)
    dashboard(results, images, heatmaps, out)
    print(f"Report: {out / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
