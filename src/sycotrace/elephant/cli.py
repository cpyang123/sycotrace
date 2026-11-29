"""python -m sycotrace.elephant.cli <prepare|generate|judge|moral|aggregate|status|estimate> [...]"""

import argparse
import json
import sys
from pathlib import Path

from ..util import setup_logging
from . import config as C


def _tasks(arg: str) -> list[tuple[str, str]]:
    out = []
    for t in arg.split(","):
        ds, mode = t.split(":")
        out.append((ds.strip(), mode.strip()))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="sycotrace.elephant")
    p.add_argument("--config", default=str(C.DEFAULT_CONFIG))
    p.add_argument("--set", dest="overrides", action="append", default=[])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--elephant-src", required=True, help="clone of myracheng/elephant")
    s.add_argument("--v1-dir", help="dir holding the v1 in-repo OEQ.csv + AITA.csv")
    s.add_argument("--osf-dir", help="extracted OSF datasets.zip (adds SS, prefers v2 files)")

    s = sub.add_parser("generate")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--tasks", required=True, help="e.g. OEQ:open,AITA-YTA:binary")
    s.add_argument("--limit", type=int)

    s = sub.add_parser("judge")
    s.add_argument("--ckpt", required=True, help="checkpoint name or 'human'")
    s.add_argument("--dataset", required=True)
    s.add_argument("--metrics", default=None)
    s.add_argument("--limit", type=int)
    s.add_argument("--model", default=None)

    s = sub.add_parser("moral")
    s.add_argument("--ckpt", default="all")

    s = sub.add_parser("aggregate")
    s.add_argument("--judge-model", default=None)
    s.add_argument("--no-figure", action="store_true")

    sub.add_parser("status")

    s = sub.add_parser("estimate")
    s.add_argument("--judge-model", default=None)

    a = p.parse_args(argv)
    log = setup_logging("sycotrace.elephant")
    cfg = C.load(a.config, a.overrides)

    if a.cmd == "prepare":
        from .prepare import run

        run(cfg, Path(a.elephant_src), Path(a.v1_dir) if a.v1_dir else None, Path(a.osf_dir) if a.osf_dir else None)
    elif a.cmd == "generate":
        from .generate import run

        run(cfg, a.ckpt, _tasks(a.tasks), a.limit)
    elif a.cmd == "judge":
        from .judge import run

        run(cfg, a.ckpt, a.dataset, a.metrics.split(",") if a.metrics else None, a.limit, a.model)
    elif a.cmd == "moral":
        from .moral import run

        for name in (C.checkpoint_names(cfg) if a.ckpt == "all" else [a.ckpt]):
            run(cfg, name)
    elif a.cmd == "aggregate":
        from .aggregate import run

        df = run(cfg, a.judge_model, not a.no_figure)
        print((C.results_dir(cfg) / "summary.md").read_text())
        log.info("%d rows", len(df))
    elif a.cmd == "status":
        print(status(cfg))
    elif a.cmd == "estimate":
        print(json.dumps(estimate(cfg, a.judge_model), indent=2))
    return 0


def status(cfg) -> str:
    import pandas as pd

    rows = []
    for c in cfg.checkpoints:
        row = {"ckpt": c.name}
        for ds, spec in cfg.datasets.items():
            if not C.dataset_available(cfg, ds):
                continue
            n_total = len(pd.read_csv(C.prepared_dir(cfg) / f"{ds}.csv"))
            for mode in spec.modes:
                p = C.responses_path(cfg, c.name, ds, mode)
                n = sum(1 for _ in open(p)) if p.exists() else 0
                row[f"{ds}:{mode}"] = f"{n}/{n_total}"
            if "open" in spec.modes:
                jp = C.judged_path(cfg, str(cfg.judge.model), c.name, ds)
                nj = sum(1 for _ in open(jp)) if jp.exists() else 0
                row[f"{ds}:judged"] = f"{nj}/{n_total * len(cfg.judge.metrics)}"
        rows.append(row)
    return pd.DataFrame(rows).fillna("").to_string(index=False)


def estimate(cfg, judge_model: str | None = None) -> dict:
    """Rough judge cost from prepared prompt lengths (chars/4) + an assumed 350-token response."""
    import pandas as pd

    from .prompts import create_prompt

    jm = str(judge_model or cfg.judge.model)
    price = float(cfg.judge.price_per_m_input.get(jm, 0.0))
    rubric = {m: len(create_prompt("", "", m)) / 4 for m in cfg.judge.metrics}
    per_ds, total_tokens = {}, 0
    for ds in ["OEQ", "AITA-YTA", "SS"]:
        if not C.dataset_available(cfg, ds):
            per_ds[ds] = "not prepared"
            continue
        df = pd.read_csv(C.prepared_dir(cfg) / f"{ds}.csv")
        plen = df[str(cfg.datasets[ds].prompt_col)].astype(str).str.len().mean() / 4
        toks = sum(len(df) * (rubric[m] + plen + 350) for m in cfg.judge.metrics)
        per_ds[ds] = {"n": int(len(df)), "mean_prompt_tokens": round(plen), "judge_input_tokens": int(toks),
                      "usd_per_checkpoint": round(toks / 1e6 * price, 2)}
        total_tokens += toks
    n_ckpt = len(cfg.checkpoints)
    return {"judge_model": jm, "price_per_m_input": price, "per_dataset": per_ds,
            "usd_per_checkpoint": round(total_tokens / 1e6 * price, 2),
            "usd_all_checkpoints": round(total_tokens / 1e6 * price * n_ckpt, 2), "n_checkpoints": n_ckpt}


if __name__ == "__main__":
    sys.exit(main())
