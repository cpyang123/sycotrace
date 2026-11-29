"""Single entry point: python -m sycotrace.cli <stage|status> --config <yaml>."""

import argparse
import sys

from .config import get_git_sha, load_config
from .util import setup_logging


def main(argv=None):
    p = argparse.ArgumentParser(prog="sycotrace")
    p.add_argument("stage", help="m1_contrast | m1_heldout | m1_persona_gen | m1_persona_judge | "
                                 "m2_extract | m3_ab_eval | m3_steer_gen | m3_judge | m3_select | "
                                 "m3_ppl_sweep | m4_score | m4_report | status | list-revisions")
    p.add_argument("--config", required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   help="dotlist override, e.g. --set steer.n_prompts=8")
    p.add_argument("--smoke-test", action="store_true",
                   help="tiny end-to-end run (separate hash keys)")
    args = p.parse_args(argv)

    log = setup_logging("sycotrace")
    cfg = load_config(args.config, args.overrides, smoke=args.smoke_test)
    log.info("stage=%s git=%s smoke=%s", args.stage, get_git_sha(), bool(cfg.get("smoke")))

    if args.stage == "status":
        from .status import report

        print(report(cfg))
        return 0
    if args.stage == "list-revisions":
        from .hf_utils import list_revisions

        for r in list_revisions(str(cfg.model.id)):
            print(r)
        return 0

    dispatch = {
        "m1_contrast": "sycotrace.contrast.build",
        "m1_heldout": "sycotrace.contrast.heldout",
        "m3_ab_eval": "sycotrace.steer.ab_eval",
        "m1_persona_gen": "sycotrace.contrast.persona_gen",
        "m1_persona_judge": "sycotrace.contrast.persona_judge",
        "m2_extract": "sycotrace.extract.extract",
        "m3_steer_gen": "sycotrace.steer.steering",
        "m3_ppl": "sycotrace.steer.ppl_curve",
        "m3_ppl_sweep": "sycotrace.steer.ppl_sweep",
        "m4_score": "sycotrace.scoring.score",
        "m4_report": "sycotrace.scoring.stage_report",
    }
    if args.stage in dispatch:
        import importlib

        mod = importlib.import_module(dispatch[args.stage])
        mod.run(cfg)
        return 0
    if args.stage == "m3_judge":
        from .steer.evaluate import run_judge

        run_judge(cfg)
        return 0
    if args.stage == "m3_select":
        from .steer.evaluate import run_select

        run_select(cfg)
        return 0
    p.error(f"unknown stage {args.stage}")


if __name__ == "__main__":
    sys.exit(main())
