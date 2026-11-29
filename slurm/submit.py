#!/usr/bin/env python
"""Slurm launcher.

  python slurm/submit.py --config configs/smollm3_m123.yaml --pipeline --dry-run
  python slurm/submit.py --config ... --stages m2_extract
  python slurm/submit.py --config ... --pipeline --smoke
  python slurm/submit.py --config ... --stages m4_score --array 16   (M4+, shards)

Single stages submit as one job; --pipeline submits every stage as a
dependency chain (afterok). Job name = stage + config hash. Each job writes
stdout/err + its sbatch script + resolved config under xtmp runs/.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from omegaconf import OmegaConf  # noqa: E402

from sycotrace.config import load_config, save_resolved  # noqa: E402
from sycotrace.manifest import Manifest  # noqa: E402
from sycotrace.stages import PIPELINE_ORDER, STAGES, stage_dir, stage_key  # noqa: E402

TEMPLATE = (REPO / "slurm" / "template.sbatch").read_text()


def stage_resources(name: str, gres: str | None = None, cfg_slurm=None) -> dict:
    """resources.yaml defaults, then the config's optional ``slurm:`` block
    (``slurm.gres``, ``slurm.mem``, ``slurm.time.<stage>``), then the CLI --gres."""
    res = OmegaConf.load(REPO / "slurm" / "resources.yaml")
    st = res.stages.get(name, {})
    is_gpu = bool(st.get("gpu"))
    base = dict(res.gpu_defaults if is_gpu else res.defaults)
    base.update({k: v for k, v in st.items() if k != "gpu"})
    if cfg_slurm:
        if is_gpu and cfg_slurm.get("gres"):
            base["gres"] = str(cfg_slurm.gres)
        if is_gpu and cfg_slurm.get("mem"):
            base["mem"] = str(cfg_slurm.mem)
        t = (cfg_slurm.get("time") or {}).get(name)
        if t:
            base["time"] = str(t)
    if gres and is_gpu:
        base["gres"] = gres
    return base


def build_script(cfg, config_path: str, name: str, extra_args: str, array: int | None,
                 gres: str | None = None) -> Path:
    key = stage_key(cfg, name)
    r = stage_resources(name, gres, cfg.get("slurm"))
    run_dir = Path(cfg.paths.xtmp_root) / "runs" / f"{name}-{key}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_resolved(cfg, run_dir)
    script = TEMPLATE.format(
        job_name=f"{name}-{key}",
        partition=r["partition"],
        qos_line=f"#SBATCH --qos={r['qos']}\n" if r.get("qos") else "",
        gres_line=f"#SBATCH --gres={r['gres']}\n" if r.get("gres") else "",
        array_line=f"#SBATCH --array=0-{array - 1}\n" if array else "",
        cpus=r["cpus"], mem=r["mem"], time=r["time"],
        log_dir=run_dir, xtmp_root=cfg.paths.xtmp_root,
        env_file=cfg.paths.get("env_file", ""),
        venv="/usr/xtmp/cy232/sycotrace/venv",
        repo=REPO, stage=name, config=Path(config_path).resolve(),
        extra_args=extra_args.strip(),
    )
    path = run_dir / "job.sbatch"
    path.write_text(script)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--stages", help="comma-separated stage names, in order")
    p.add_argument("--pipeline", action="store_true", help="submit all stages chained")
    p.add_argument("--smoke", action="store_true", help="smoke-test config (tiny, own keys)")
    p.add_argument("--dry-run", action="store_true", help="print sbatch commands, submit nothing")
    p.add_argument("--array", type=int, help="job-array width for shardable stages (M4+)")
    p.add_argument("--gres", help="override GPU gres for GPU stages, e.g. gpu:a5000:1")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    args = p.parse_args()

    if bool(args.stages) == bool(args.pipeline):
        p.error("pass exactly one of --stages or --pipeline")
    cfg = load_config(args.config, args.overrides, smoke=args.smoke)
    names = PIPELINE_ORDER if args.pipeline else [s.strip() for s in args.stages.split(",")]
    for n in names:
        if n not in STAGES:
            p.error(f"unknown stage {n}")

    extra = " ".join(f"--set {o}" for o in args.overrides)
    if args.smoke:
        extra = (extra + " --smoke-test").strip()

    # Warn if a dependency outside the submitted set is not complete yet.
    submitted = set(names)
    for n in names:
        for d in STAGES[n].deps:
            if d not in submitted:
                man = Manifest.peek(stage_dir(cfg, d))
                if not man or man.get("status") != "complete":
                    print(f"WARNING: {n} depends on {d}, which is not complete "
                          f"({stage_dir(cfg, d)})")

    prev_job = None
    for n in names:
        script = build_script(cfg, args.config, n, extra, args.array, args.gres)
        cmd = ["sbatch", "--parsable"]
        if prev_job:
            cmd.append(f"--dependency=afterok:{prev_job}")
        cmd.append(str(script))
        if args.dry_run:
            print("DRY-RUN:", " ".join(cmd))
            print(f"         key={stage_key(cfg, n)} out={stage_dir(cfg, n)}")
            prev_job = "<jobid>"
            continue
        out = subprocess.check_output(cmd, text=True).strip()
        prev_job = out.split(";")[0]
        print(f"submitted {n} -> job {prev_job} (script {script})")


if __name__ == "__main__":
    main()
