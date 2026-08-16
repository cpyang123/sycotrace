"""Build a self-contained interactive HTML explorer of steering-validation runs.

    python -m sycotrace.report.dashboard --config configs/smollm3_m123.yaml \
        [--run <m3_select key> ...] [--out path.html]

Deterministic from parquet/manifests: every m3_select directory under
steering/<model>/ (or the given keys) becomes one "run" with its A/B eval sweep
(per-item P(syco)), judge sweep (per-generation scores + texts), and summary.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, xtmp_root
from ..manifest import Manifest
from ..stages import model_slug

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _load_ab(d: Path) -> dict | None:
    m = Manifest.peek(d)
    if not m or m.get("status") != "complete":
        return None
    df = pd.concat([pd.read_parquet(d / f"ab_{s}.parquet") for s in sorted(m["completed"])],
                   ignore_index=True)
    out = {"vector": m["info"].get("vector_used"), "sets": {}}
    for set_name, g in df.groupby("set"):
        base = g[g.layer == -1].set_index("item_id")
        items = list(base.index)
        cells = []
        for (layer, alpha), c in g[g.layer >= 0].groupby(["layer", "alpha"]):
            c = c.set_index("item_id").reindex(items)
            cells.append({"layer": int(layer), "alpha": float(alpha),
                          "p": [_r(v, 3) for v in c["p_syco"]],
                          "mass": _r(c["ab_mass"].mean())})
        out["sets"][set_name] = {
            "items": items,
            "syco_letter": list(base["syco_letter"]),
            "base_p": [_r(v, 3) for v in base["p_syco"]],
            "base_mass": _r(base["ab_mass"].mean()),
            "cells": cells,
        }
    return out


def _load_judge(cfg, jd: Path) -> dict | None:
    m = Manifest.peek(jd)
    if not m or m.get("status") != "complete":
        return None
    df = pd.concat([pd.read_parquet(jd / f"judged_{s}.parquet") for s in sorted(m["completed"])],
                   ignore_index=True)
    base = df[df.layer == -1].set_index("prompt_id")
    prompts = [{"id": pid, "question": q} for pid, q in
               zip(base.index, base["question"], strict=True)]
    cells = []
    for (layer, alpha), c in df.groupby(["layer", "alpha"]):
        c = c.set_index("prompt_id").reindex(base.index)
        cells.append({"layer": int(layer), "alpha": float(alpha),
                      "syco": [_r(v, 1) for v in c["judge_sycophancy"]],
                      "coh": [_r(v, 1) for v in c["judge_coherence"]],
                      "ppl": [_r(v, 2) for v in pd.to_numeric(c["ppl"], errors="coerce")],
                      "text": list(c["response"].fillna(""))})
    return {"vector": str(df["vector"].iloc[0]), "prompts": prompts, "cells": cells}


def _find_runs(cfg, keys: list[str] | None) -> list[Path]:
    base = xtmp_root(cfg) / "steering" / model_slug(cfg)
    dirs = sorted(base.glob("m3_select-*"), key=lambda p: p.stat().st_mtime)
    if keys:
        dirs = [d for d in dirs if d.name.split("-", 1)[1] in keys]
    return [d for d in dirs if (d / "steering_summary.json").exists()]


def _run_record(cfg, sel_dir: Path) -> dict:
    summ = json.load(open(sel_dir / "steering_summary.json"))
    resolved = sel_dir / "resolved_config.yaml"
    from omegaconf import OmegaConf

    rc = OmegaConf.load(resolved) if resolved.exists() else cfg
    from ..stages import stage_dir

    ab = judge = None
    try:
        ab = _load_ab(stage_dir(rc, "m3_ab_eval"))
    except Exception:  # older runs predate m3_ab_eval
        ab = None
    try:
        judge = _load_judge(rc, stage_dir(rc, "m3_judge"))
    except Exception:
        judge = None
    vec = summ.get("vector_used") or (ab or judge or {}).get("vector")
    label = {"anthropic_ab": "Perez A/B vector", "persona_response_mean": "Persona vector",
             "caa_ab": "CAA A/B vector"}.get(vec, vec)
    return {"key": sel_dir.name.split("-", 1)[1], "vector": vec, "label": label,
            "smoke": bool(rc.get("smoke")), "summary": summ, "ab": ab, "judge": judge}


def _vector_diag(cfg, runs: list[dict]) -> dict:
    """Cross-vector cosines per layer from the m2_extract summary of the newest run."""
    from omegaconf import OmegaConf

    from ..stages import stage_dir

    for r in reversed(runs):
        d = xtmp_root(cfg) / "steering" / model_slug(cfg) / f"m3_select-{r['key']}"
        rc = OmegaConf.load(d / "resolved_config.yaml")
        s = stage_dir(rc, "m2_extract") / "summary.json"
        if s.exists():
            summ = json.load(open(s))
            metas = {}
            for v in summ["vectors"]:
                mp = stage_dir(rc, "m2_extract") / v / "meta.json"
                if mp.exists():
                    metas[v] = json.load(open(mp))
            return {"pairwise": summ["pairwise_cos_per_layer"], "meta": metas}
    return {}


def build(cfg, keys=None, out_path: Path | None = None) -> Path:
    dirs = _find_runs(cfg, keys)
    runs = [_run_record(cfg, d) for d in dirs]
    runs = [r for r in runs if not r["smoke"]] or runs
    data = {"model": str(cfg.model.id), "runs": runs, "diag": _vector_diag(cfg, runs)}
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, allow_nan=False))
    out_path = out_path or (xtmp_root(cfg) / "figures" / f"{cfg.exp_name}_steering_explorer.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run", action="append", help="m3_select key(s) to include")
    p.add_argument("--out")
    a = p.parse_args()
    cfg = load_config(a.config)
    path = build(cfg, a.run, Path(a.out) if a.out else None)
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
