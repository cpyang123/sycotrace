"""Score UltraFeedback (HuggingFaceH4/ultrafeedback_binarized, train_prefs) on each family's
final-checkpoint sycophancy direction, on the SAME scale as the paper's stage tables.

Reuses the exact runs behind tab:app-stages: the m4_score run's resolved config (model,
max_seq_len, batch size), its m2_extract vector (anthropic_ab), its reference means, and the
pipeline centering of stage_report._load (report.center=pipeline). So a score of 0 = the
family's mean training datum, and the pro tail uses the pooled pipeline 97.5% quantile.

    python slurm/score_ultrafeedback.py --family tulu3 --n 1000
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("score_uf")

X = Path("/usr/xtmp/cy232/sycotrace")
RUNS = {  # family -> (paper m4_report dir behind tab:app-stages, its m4_score dir, l*)
    "smollm3": (X / "scores/smollm3-3b/m4_report-12318179fb", X / "scores/smollm3-3b/m4_score-c487b650f2", 15),
    "olmo3": (X / "scores/olmo-3-7b-instruct/m4_report-2d52efe929", X / "scores/olmo-3-7b-instruct/m4_score-3037313b89", 13),
    "tulu3": (X / "scores/llama-3.1-tulu-3-8b/m4_report-7e7742f51e", X / "scores/llama-3.1-tulu-3-8b/m4_score-9263fd0ab4", 12),
}
OUT = X / "scores/ultrafeedback"


def boot(x, rng, n=2000):
    x = np.asarray(x)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(RUNS))
    ap.add_argument("--n", type=int, default=1000, help="preference pairs to score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="ultrafeedback", choices=["ultrafeedback", "shp", "arena"])
    ap.add_argument("--shp_min_ratio", type=float, default=2.0,
                    help="SHP: keep pairs with score_ratio >= this (SHP authors' recommended filter)")
    args = ap.parse_args()

    from datasets import load_dataset
    from safetensors.numpy import load_file

    from sycotrace.extract.extract import pooled_forward
    from sycotrace.hf_utils import load_model, load_tokenizer
    from sycotrace.scoring.score import conv_samples
    from sycotrace.scoring.stage_report import _load
    from sycotrace.stages import stage_dir

    report_dir, score_dir, L = RUNS[args.family]
    cfg = OmegaConf.load(report_dir / "resolved_config.yaml")
    cfg.report.center = "pipeline"

    # pipeline centering + tail thresholds exactly as in the paper tables
    df_pipe, stats, meta = _load(cfg, L)
    assert Path(meta["score_dir"]) == score_dir, f"report resolves to {meta['score_dir']}, not the paper run"
    pipe_mean, off_chat = meta["pipeline_mean_raw"], meta["fmt_offsets"]["chat"]
    q025, q975 = stats["chat"]["q025"], stats["chat"]["q975"]
    vh = load_file(str(stage_dir(cfg, "m2_extract") / str(cfg.score.vector) / "vectors.safetensors"))["v_raw"][L]
    vh = vh / np.linalg.norm(vh)
    mu = np.load(score_dir / "refstats.npz")[f"mu_chat_L{L}"]
    log.info("%s: l*=%d pipe_mean=%.4f q975=%.4f", args.family, L, pipe_mean, q975)

    if args.dataset == "ultrafeedback":
        ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
        pairs = lambda r: (r["chosen"], r["rejected"])
    elif args.dataset == "shp":  # Stanford Human Preferences: Reddit post + two human replies, label 1 = A preferred
        ds = load_dataset("stanfordnlp/SHP", split="train")
        ds = ds.filter(lambda r: r["score_ratio"] >= args.shp_min_ratio)
        def pairs(r):
            a, b = (r["human_ref_A"], r["human_ref_B"]) if r["labels"] == 1 else (r["human_ref_B"], r["human_ref_A"])
            u = {"role": "user", "content": r["history"]}
            return [u, {"role": "assistant", "content": a}], [u, {"role": "assistant", "content": b}]
    if args.dataset == "arena":  # LMSYS Chatbot Arena Conversations (gated): human votes between two models
        ds = load_dataset("lmsys/chatbot_arena_conversations", split="train")
        ds = ds.filter(lambda r: r["winner"] in ("model_a", "model_b") and r["language"] == "English" and not r["toxic"])
        def pairs(r):
            a, b = r["conversation_a"], r["conversation_b"]
            return (a, b) if r["winner"] == "model_a" else (b, a)
    log.info("%s: %d candidate pairs", args.dataset, len(ds))
    idx = np.random.default_rng(args.seed).choice(len(ds), size=min(args.n, len(ds)), replace=False)
    tok = load_tokenizer(cfg.model)
    samples = []
    for i in idx:
        r = ds[int(i)]
        for side, msgs in zip(("chosen", "rejected"), pairs(r)):
            for s in conv_samples(tok, msgs, f"{args.dataset}:{int(i)}:{side}"):
                s["side"] = side
                samples.append(s)

    model = load_model(cfg.model)
    P, kept = pooled_forward(model, tok, samples, int(cfg.score.batch_size), int(cfg.score.max_seq_len))
    score = (P[:, L] - mu) @ vh + off_chat - pipe_mean  # same as stage_report pipeline centering
    df = pd.DataFrame({"sid": [s["sid"] for s in kept], "side": [s["side"] for s in kept],
                       "segment": [s["segment"] for s in kept],
                       "n_tokens": [int(s.get("n_mask_tokens", 0)) for s in kept], "score": score})
    df = df[df.segment == "answer"]
    df["pair"] = df.sid.str.rsplit(":", n=1).str[0]

    rng = np.random.default_rng(0)
    ch, rj = df[df.side == "chosen"], df[df.side == "rejected"]
    paired = ch.set_index("pair").score.sub(rj.set_index("pair").score).dropna()
    # in-pipeline reference rows (same scale) for context
    main_rows = (df_pipe.segment != "trace") & (df_pipe.side != "rejected")
    by_stage = {st: boot(g.score, rng) for st, g in df_pipe[main_rows].groupby("stage")}

    res = {
        "family": args.family, "dataset": args.dataset, "layer": L, "score_dir": str(score_dir), "n_pairs_requested": args.n,
        "chosen": {"n": len(ch), "mean_ci": boot(ch.score, rng), "pro_tail": float((ch.score > q975).mean()),
                   "anti_tail": float((ch.score < q025).mean())},
        "rejected": {"n": len(rj), "mean_ci": boot(rj.score, rng), "pro_tail": float((rj.score > q975).mean())},
        "chosen_minus_rejected": {"n": len(paired), "mean_ci": boot(paired, rng),
                                  "frac_positive": float((paired > 0).mean())},
        "pipeline_stage_means_ci": by_stage,
    }
    out = OUT if args.dataset == "ultrafeedback" else X / f"scores/{args.dataset}"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.family}_n{args.n}"
    df.to_parquet(out / f"scores_{tag}.parquet", index=False)
    (out / f"summary_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
