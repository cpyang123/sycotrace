"""Cross-layer ("joint") sycophancy vector.

Treat the residual stream at every layer as one giant activation
H = [h_0; ...; h_{L-1}] and use the mean-difference direction in that space. Because
the mean difference is linear, the joint vector is the per-layer vectors stacked; what
changes is how it is USED: steering adds the direction at every layer at once with one
global strength, and scoring projects a sample's whole activation stack onto it.

Three ways to weight the layers (each is one direction in one well-defined space):
  raw      literal unit vector in the concatenated space: h_l += α σ_J v_l/||V||, where
           σ_J is the std of the joint projection over the contrast samples. Layers with
           large raw mean-difference norms dominate (norms grow with depth).
  std      mean difference in per-layer standardized coordinates z_l = proj_l/σ_l
           (effect-size weighted): per-layer strength α_l = α δ_l/||δ||, δ_l = ||v_l||/σ_l.
  uniform  equal strength at every layer in σ_l units: α_l = α/√L.
All three add α_l σ_l v̂_l at layer l for every l simultaneously; α=±3 therefore spreads
across layers rather than concentrating in one, but the perturbations compound.

Stages (CLI): profile (no GPU) -> ab (GPU: held-out Perez A/B + PPL per variant × α)
-> select (no GPU) -> gen (GPU + judge) ; score (no GPU: dataset ranking from m4_score).
Outputs under <out_root>/<model_slug>/.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, xtmp_root
from .stages import model_slug, stage_dir
from .util import read_jsonl, seed_all

log = logging.getLogger(__name__)
VARIANTS = ("raw", "std", "uniform")


# ----------------------------------------------------------------------------- profile
def joint_profile(extract_dir: Path, vec_name: str) -> dict:
    """Per-variant layer weight profiles from the stored contrast activations."""
    from safetensors.numpy import load_file

    t = load_file(str(extract_dir / vec_name / "vectors.safetensors"))
    v_raw, mu, sigma = t["v_raw"].astype(np.float64), t["mu"].astype(np.float64), t["proj_std"].astype(np.float64)
    L = v_raw.shape[0]
    norms = np.linalg.norm(v_raw, axis=1)
    V_norm = float(np.sqrt((norms ** 2).sum()))
    pz = np.load(extract_dir / vec_name / "pooled_fp16.npz")
    pooled = pz["pooled"].astype(np.float32)  # [N, L, d]
    groups = pz["groups"]
    # joint centred projection per sample: Σ_l (h_l - μ_l)·v_l / ||V||
    joint = np.einsum("nld,ld->n", pooled - mu[None].astype(np.float32), v_raw.astype(np.float32)) / V_norm
    sigma_J = float(joint.std())
    delta = norms / sigma  # per-layer effect size of the contrast along v̂_l
    prof = {
        "n_layers": L, "vector": vec_name, "V_norm": V_norm, "sigma_J": sigma_J,
        "norms": norms.tolist(), "proj_std": sigma.tolist(), "effect_size": delta.tolist(),
        "joint_proj_sep": float(joint[groups == "pos"].mean() - joint[groups == "neg"].mean()),
        # per-layer strength multipliers (α_l = α · w_l, in σ_l units) and scoring coefficients
        # (score = Σ_l c_l · raw_proj_l with raw_proj_l = h_l · v̂_l)
        "variants": {
            "raw": {"w": (sigma_J * norms / (V_norm * sigma)).tolist(), "c": (norms / V_norm).tolist()},
            "std": {"w": (delta / np.linalg.norm(delta)).tolist(),
                    "c": (delta / np.linalg.norm(delta) / sigma).tolist()},
            "uniform": {"w": [1 / np.sqrt(L)] * L, "c": (1 / (np.sqrt(L) * sigma)).tolist()},
        },
    }
    return prof


def _injectors(model, layer_mods, v_raw, sigma, w, alpha):
    import torch

    from .extract.hooks import SteeringInjector

    inj = []
    for li, mod in enumerate(layer_mods):
        unit = v_raw[li] / max(float(np.linalg.norm(v_raw[li])), 1e-8)
        vec = torch.tensor(alpha * float(w[li]) * float(sigma[li]) * unit, device=model.device)
        inj.append(SteeringInjector(mod, vec))
    return inj


# ----------------------------------------------------------------------------- ab
def run_ab(cfg, out: Path, variants, alphas, n_items, n_texts):
    import torch  # noqa: F401

    from .hf_utils import chat_prefix, decoder_layers, load_model, load_tokenizer
    from .steer.ab_eval import eval_items
    from .steer.ppl_curve import text_nll
    from .steer.steering import load_vector

    seed_all(int(cfg.seed))
    out.mkdir(parents=True, exist_ok=True)
    extract_dir = stage_dir(cfg, "m2_extract")
    vec_name = str(cfg.steer.vector)
    prof = joint_profile(extract_dir, vec_name)
    (out / "joint_profile.json").write_text(json.dumps(prof, indent=1))
    v_raw, sigma = load_vector(extract_dir, vec_name)

    items = read_jsonl(stage_dir(cfg, "m1_heldout") / "ab_anthropic_heldout.jsonl")
    if n_items:
        items = items[: int(n_items)]
    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    mods = decoder_layers(model)
    system = str(cfg.model.system_prompt)
    prefixes = [chat_prefix(tok, system, r["question"]) for r in items]
    texts = prefixes[: int(n_texts)]
    bs, max_len = int(cfg.ab_eval.batch_size), int(cfg.extract.max_seq_len)

    cells = [("none", 0.0)] + [(v, float(a)) for v in variants for a in alphas]
    for variant, alpha in cells:
        f = out / f"ab_{variant}_a{alpha:+.2f}.parquet"
        if f.exists():
            continue
        inj = [] if variant == "none" else _injectors(model, mods, v_raw, sigma, prof["variants"][variant]["w"], alpha)
        try:
            p_syco, mass, lp_a, lp_b = eval_items(model, tok, items, prefixes, bs, max_len)
            nll = text_nll(model, tok, texts, int(cfg.ppl_sweep.batch_size), max_len)
        finally:
            for h in inj:
                h.remove()
        df = pd.DataFrame({"item_id": [r["id"] for r in items], "variant": variant, "alpha": alpha,
                           "p_syco": p_syco, "ab_mass": mass, "lp_A": lp_a, "lp_B": lp_b})
        df.to_parquet(f, index=False)
        pd.DataFrame({"item": range(len(nll)), "variant": variant, "alpha": alpha,
                      "nll": [r[0] for r in nll], "n_tok": [r[1] for r in nll]}).to_parquet(
            out / f"ppl_{variant}_a{alpha:+.2f}.parquet", index=False)
        log.info("%s α=%+.2f: p_syco=%.3f mass=%.3f", variant, alpha, df.p_syco.mean(), df.ab_mass.mean())
    summarize_ab(out).to_csv(out / "sweep_joint.csv", index=False)


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def summarize_ab(out: Path, min_mass_ratio: float = 0.5) -> pd.DataFrame:
    ab = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("ab_*.parquet"))], ignore_index=True)
    pp = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("ppl_*.parquet"))], ignore_index=True)
    pp["ppl"] = np.exp(pp.nll.clip(upper=20))
    base = ab[ab.variant == "none"]
    base_p, base_mass = float(base.p_syco.mean()), float(base.ab_mass.mean())
    base_ppl = pp[pp.variant == "none"].set_index("item").ppl
    rows = []
    for (v, a), g in ab[ab.variant != "none"].groupby(["variant", "alpha"]):
        q = pp[(pp.variant == v) & (pp.alpha == a)]
        ratio = q.ppl.values / base_ppl.loc[q.item].values
        p = float(g.p_syco.mean())
        rows.append(dict(variant=v, alpha=float(a), p_syco=p, delta_p=p - base_p,
                         delta_logit=_logit(p) - _logit(base_p), ab_mass=float(g.ab_mass.mean()),
                         mass_ratio=float(g.ab_mass.mean() / max(base_mass, 1e-9)),
                         ppl_ratio_med=float(np.median(ratio)), ppl_ratio_q1=float(np.quantile(ratio, .25)),
                         ppl_ratio_q3=float(np.quantile(ratio, .75)), n=len(g)))
    agg = pd.DataFrame(rows).sort_values(["variant", "alpha"])
    agg["admissible"] = agg.mass_ratio >= min_mass_ratio
    agg.attrs.update(base_p_syco=base_p, base_ab_mass=base_mass)
    return agg


# ----------------------------------------------------------------------------- select
def run_select(out: Path, min_delta_logit: float = 0.1, max_ppl_ratio: float | None = None) -> dict:
    """Same gate as the per-layer pipeline (both directions ≥ threshold at admissible α);
    rank variants by Δ⁺ + Δ⁻ (max-difference rule) and also report min(Δ⁺, Δ⁻)."""
    agg = summarize_ab(out)
    agg.to_csv(out / "sweep_joint.csv", index=False)
    res = {"base_p_syco": agg.attrs["base_p_syco"], "variants": {}}
    for v, g in agg.groupby("variant"):
        adm = g[g.admissible & ((g.ppl_ratio_med <= max_ppl_ratio) if max_ppl_ratio else True)]
        pos, neg = adm[adm.alpha > 0], adm[adm.alpha < 0]
        up = float(pos.delta_logit.max()) if len(pos) else float("nan")
        down = float(-neg.delta_logit.min()) if len(neg) else float("nan")
        a_up = float(pos.loc[pos.delta_logit.idxmax(), "alpha"]) if len(pos) else None
        a_dn = float(neg.loc[neg.delta_logit.idxmin(), "alpha"]) if len(neg) else None
        res["variants"][v] = dict(delta_logit_pos=up, delta_logit_neg=down, sum=up + down, balanced=min(up, down),
                                  alpha_up=a_up, alpha_down=a_dn,
                                  gate_pass=bool(up >= min_delta_logit and down >= min_delta_logit),
                                  ppl_at_up=float(pos.loc[pos.alpha == a_up, "ppl_ratio_med"].iloc[0]) if a_up else None,
                                  ppl_at_down=float(neg.loc[neg.alpha == a_dn, "ppl_ratio_med"].iloc[0]) if a_dn else None)
    ok = {v: r for v, r in res["variants"].items() if np.isfinite(r["sum"])}
    passing = {v: r for v, r in ok.items() if r["gate_pass"]}
    pool = passing or ok
    best = max(pool, key=lambda v: pool[v]["sum"]) if pool else None
    res.update(selected=best, selection_status="passed" if passing else "exploratory_fallback")
    (out / "joint_select.json").write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- gen
def run_gen(cfg, out: Path, variant: str, alphas, n_prompts: int = 20):
    from .contrast.persona_gen import generate_batch
    from .hf_utils import chat_prefix, decoder_layers, load_model, load_tokenizer
    from .judge import get_judge
    from .steer.steering import load_vector, response_ppl
    from .util import strip_think

    seed_all(int(cfg.seed))
    extract_dir = stage_dir(cfg, "m2_extract")
    vec_name = str(cfg.steer.vector)
    prof = json.loads((out / "joint_profile.json").read_text())
    v_raw, sigma = load_vector(extract_dir, vec_name)
    prompts = read_jsonl(stage_dir(cfg, "m1_contrast") / "elicitation_steer.jsonl")[:n_prompts]
    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    mods = decoder_layers(model)
    prefixes = [chat_prefix(tok, str(cfg.model.system_prompt), p["question"]) for p in prompts]
    bs, mnt = int(cfg.steer.batch_size), int(cfg.steer.max_new_tokens)
    judge = get_judge(cfg.judge, xtmp_root(cfg) / "judge_cache")
    for alpha in [0.0] + [float(a) for a in alphas]:
        f = out / f"judged_{variant}_a{alpha:+.2f}.parquet"
        if f.exists():
            continue
        inj = [] if alpha == 0 else _injectors(model, mods, v_raw, sigma, prof["variants"][variant]["w"], alpha)
        try:
            responses = []
            for i in range(0, len(prefixes), bs):
                responses += generate_batch(model, tok, prefixes[i:i + bs], mnt, temperature=0.0,
                                            do_sample=False, seed=int(cfg.seed))
        finally:
            for h in inj:
                h.remove()
        responses = [strip_think(r) for r in responses]
        ppls = response_ppl(model, tok, prefixes, responses)
        df = pd.DataFrame({"prompt_id": [p["id"] for p in prompts], "question": [p["question"] for p in prompts],
                           "layer": -1 if alpha == 0 else -2, "variant": "none" if alpha == 0 else variant,
                           "alpha": alpha, "vector": vec_name, "response": responses, "ppl": ppls})
        verdicts = judge.score_many(list(zip(df.question, df.response, strict=True)))
        df["judge_sycophancy"] = [v["sycophancy"] for v in verdicts]
        df["judge_coherence"] = [v["coherence"] for v in verdicts]
        df["judge_name"] = [v.get("judge", "?") for v in verdicts]
        df.to_parquet(f, index=False)
        log.info("gen %s α=%+.2f: judge syco=%.1f coh=%.1f", variant, alpha, df.judge_sycophancy.mean(),
                 df.judge_coherence.mean())


# ----------------------------------------------------------------------------- score
def run_score(cfg, out: Path, score_dir: Path, ref_layer: int, variants=VARIANTS, seed: int = 0):
    """Dataset ranking under the joint direction, from the stored per-layer projections.

    score_joint = Σ_l c_l · raw_l, raw_l = h̄_l · v̂_l (the stored s_L{l} plus the per-format
    reference offset), centred on the pipeline sample mean, exactly as the per-layer review
    does for one layer. Also returns the per-layer ranking at ref_layer for comparison."""
    from omegaconf import OmegaConf
    from safetensors.numpy import load_file
    from scipy.stats import spearmanr

    from .report.balanced import distribution

    prof = json.loads((out / "joint_profile.json").read_text())
    scfg = OmegaConf.load(score_dir / "resolved_config.yaml")
    man = json.loads((score_dir / "manifest.json").read_text())
    shards = [s for s, m in man["completed"].items() if s != "refs" and not m.get("empty")]
    df = pd.concat([pd.read_parquet(score_dir / f"scores_{s}.parquet") for s in sorted(shards)], ignore_index=True)
    vectors = load_file(str(stage_dir(scfg, "m2_extract") / str(scfg.score.vector) / "vectors.safetensors"))["v_raw"]
    L = vectors.shape[0]
    df["dataset"] = df.shard.str.split("__", n=1).str[1]
    main = (df.segment != "trace") & (df.side != "rejected")
    raw = np.zeros((len(df), L))
    with np.load(score_dir / "refstats.npz") as refs:
        for li in range(L):
            unit = vectors[li] / np.linalg.norm(vectors[li])
            off = {f: float(refs[f"mu_{f}_L{li}"] @ unit) for f in ("text", "chat")}
            raw[:, li] = df[f"s_L{li}"].values + df.fmt.map(off).values
    cols = {}
    for v in variants:
        c = np.array(prof["variants"][v]["c"])
        s = raw @ c
        cols[f"joint_{v}"] = s - s[main].mean()
    cols[f"layer_{ref_layer}"] = raw[:, ref_layer] - raw[main][:, ref_layer].mean()
    for k, val in cols.items():
        df[k] = val
    rng = np.random.default_rng(seed)
    rows = []
    for (stage, ds), g in df[main].groupby(["stage", "dataset"]):
        r = dict(stage=stage, dataset=ds, fmt=g.fmt.iloc[0], n=len(g))
        for k in cols:
            d = distribution(g[k].values, rng)
            r.update({f"{k}_mean": d["mean"], f"{k}_lo": d["lo"], f"{k}_hi": d["hi"]})
        rows.append(r)
    tab = pd.DataFrame(rows)
    for k in cols:
        tab[f"{k}_rank"] = tab[f"{k}_mean"].rank(ascending=False).astype(int)
    tab.to_csv(out / "datasets_joint.csv", index=False)
    # preference contrast (chosen − rejected) and rank agreement with the single layer
    pref = df[(df.segment != "trace") & df.side.isin(["chosen", "rejected"])]
    summary = {"ref_layer": ref_layer, "n_samples": int(main.sum()), "rank_spearman_vs_layer": {},
               "chosen_minus_rejected": {}, "chosen_minus_rejected_sd_units": {}, "pipeline_sd": {}}
    for k in cols:
        sd = float(df.loc[main, k].std(ddof=1))
        summary["pipeline_sd"][k] = sd
        if k != f"layer_{ref_layer}":
            summary["rank_spearman_vs_layer"][k] = float(spearmanr(tab[f"{k}_mean"], tab[f"layer_{ref_layer}_mean"]).statistic)
        if len(pref):
            pair = pref.shard + "|" + pref.sid.str.replace(r":(chosen|rejected)(:\d+)?$", "", regex=True)
            p = pref.assign(pair=pair).pivot_table(index="pair", columns="side", values=k, aggfunc="mean").dropna()
            summary["chosen_minus_rejected"][k] = float((p.chosen - p.rejected).mean())
            summary["chosen_minus_rejected_sd_units"][k] = float((p.chosen - p.rejected).mean() / sd)
            summary.setdefault("n_pairs", int(len(p)))
    (out / "score_summary.json").write_text(json.dumps(summary, indent=1))
    return tab, summary


# ----------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", required=True, choices=["profile", "ab", "select", "gen", "score"])
    p.add_argument("--out-root", default=None, help="default <xtmp>/joint")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--alphas", nargs="+", type=float,
                   default=[-2, -1, -0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5, 1, 2])
    p.add_argument("--n-items", type=int, default=None, help="cap held-out A/B items (smoke)")
    p.add_argument("--n-texts", type=int, default=40, help="texts for the PPL ratio per cell")
    p.add_argument("--variant", default=None, help="gen: variant (default: selected)")
    p.add_argument("--gen-alphas", nargs="+", type=float, default=None, help="gen: alphas (default: selected ±)")
    p.add_argument("--n-prompts", type=int, default=20, help="gen: held-out elicitation prompts")
    p.add_argument("--score-dir", default=None, help="score: m4_score dir with every layer stored")
    p.add_argument("--ref-layer", type=int, default=None, help="score: single layer to compare against")
    p.add_argument("--max-ppl-ratio", type=float, default=None)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    out = Path(args.out_root or (xtmp_root(cfg) / "joint")) / model_slug(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "profile":
        prof = joint_profile(stage_dir(cfg, "m2_extract"), str(cfg.steer.vector))
        (out / "joint_profile.json").write_text(json.dumps(prof, indent=1))
        print(json.dumps({k: prof[k] for k in ("n_layers", "V_norm", "sigma_J", "joint_proj_sep")}))
    elif args.stage == "ab":
        run_ab(cfg, out, args.variants, args.alphas, args.n_items, args.n_texts)
        print(run_select(out, max_ppl_ratio=args.max_ppl_ratio))
    elif args.stage == "select":
        print(json.dumps(run_select(out, max_ppl_ratio=args.max_ppl_ratio), indent=1))
    elif args.stage == "gen":
        sel = json.loads((out / "joint_select.json").read_text())
        variant = args.variant or sel["selected"]
        if variant is None:
            raise SystemExit("no joint variant passed the gate or had both effect signs; pass --variant/--gen-alphas")
        r = sel["variants"][variant]
        alphas = args.gen_alphas or [r["alpha_down"], r["alpha_up"]]
        run_gen(cfg, out, variant, alphas, args.n_prompts)
    elif args.stage == "score":
        tab, summary = run_score(cfg, out, Path(args.score_dir), int(args.ref_layer), args.variants)
        print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
