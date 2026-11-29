"""Submit the ELEPHANT eval as Slurm jobs.

  python slurm/elephant_submit.py --dry-run                       # print the plan
  python slurm/elephant_submit.py --smoke --ckpts tulu3_instruct   # 24-prompt timing run
  python slurm/elephant_submit.py                                  # generation for every checkpoint
  python slurm/elephant_submit.py --judge                          # ... plus judge jobs chained afterok
  python slurm/elephant_submit.py --post-only                      # moral + aggregate on what exists
  python slurm/elephant_submit.py --judge-only --judge-human       # judge jobs only (chained to queued generation jobs)

One GPU job per (checkpoint, open dataset); all binary tasks of a checkpoint share one GPU job.
Judge jobs (CPU partition) depend on their generation job; a final CPU job runs moral + aggregate.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sycotrace.elephant import config as C  # noqa: E402

TEMPLATE = (REPO / "slurm" / "elephant_template.sbatch").read_text()
VENV = "/usr/xtmp/cy232/sycotrace/venv"


def render(cfg, job_name, command, *, gpu: bool, time: str, dep: str | None, log_dir: Path, gres: str | None):
    res = cfg.slurm.gpu if gpu else cfg.slurm.cpu
    return TEMPLATE.format(
        job_name=job_name, partition=res.partition,
        gres_line=f"#SBATCH --gres={gres or res.gres}\n" if gpu else "",
        dep_line=f"#SBATCH --dependency={dep}\n" if dep else "",
        cpus=res.cpus, mem=res.mem, time=time, log_dir=log_dir, hf_home=cfg.hf_home,
        hf_offline=1 if gpu else 0, env_file=cfg.env_file, venv=VENV, repo=REPO,
        config=str(C.DEFAULT_CONFIG), command=command)


def queued_job(name: str) -> str | None:
    """Job id of a pending/running Slurm job with this exact name (None if absent)."""
    out = subprocess.run(["squeue", "-h", "-u", "cy232", "-n", name, "-o", "%i"], capture_output=True, text=True).stdout
    ids = [x for x in out.split() if x]
    return ids[0] if ids else None


def sbatch(script: str, path: Path, dry: bool) -> str:
    path.write_text(script)
    if dry:
        print(f"  [dry-run] {path.name}")
        return "DRY"
    out = subprocess.run(["sbatch", "--parsable", str(path)], check=True, capture_output=True, text=True).stdout
    jid = out.strip().split(";")[0]
    print(f"  submitted {jid}  {path.name}")
    return jid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(C.DEFAULT_CONFIG))
    ap.add_argument("--ckpts", default="all", help="comma list of checkpoint names")
    ap.add_argument("--datasets", default="all", help="comma list; default = every prepared dataset")
    ap.add_argument("--modes", default="open,binary")
    ap.add_argument("--smoke", action="store_true", help="--limit 24 per task, short time limits")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judge", action="store_true", help="chain judge jobs after each open-generation job")
    ap.add_argument("--judge-human", action="store_true", help="also judge the human responses (once)")
    ap.add_argument("--post-only", action="store_true", help="only submit the moral+aggregate job")
    ap.add_argument("--judge-only", action="store_true",
                    help="submit judge jobs for existing/queued generation (afterok on a queued job of the same name)")
    ap.add_argument("--gres", default=None, help="override, e.g. gpu:rtx_pro_6000:1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg = C.load(a.config)
    root = C.root(cfg)
    log_dir = root / "logs"
    scripts = root / "scripts"
    log_dir.mkdir(exist_ok=True)
    scripts.mkdir(exist_ok=True)
    tag = "smoke" if a.smoke else "full"
    limit = a.limit or (24 if a.smoke else None)
    limit_arg = f" --limit {limit}" if limit else ""

    ckpts = C.checkpoint_names(cfg) if a.ckpts == "all" else a.ckpts.split(",")
    datasets = [d for d in cfg.datasets if C.dataset_available(cfg, d)] if a.datasets == "all" else a.datasets.split(",")
    modes = a.modes.split(",")
    missing = [d for d in cfg.datasets if not C.dataset_available(cfg, d)]
    if missing:
        print(f"not prepared (skipped): {missing}")

    all_jobs: list[str] = []
    if not a.post_only:
        for name in ckpts:
            c = C.checkpoint(cfg, name)
            is_3b = "smollm3" in name
            open_time = "00:40:00" if a.smoke else (cfg.slurm.time.open_3b if is_3b else cfg.slurm.time.open_7b)
            bin_time = "00:30:00" if a.smoke else cfg.slurm.time.binary
            print(f"{name}  ({c.hf}@{c.revision}, {c.format})")
            binary_tasks = [f"{d}:binary" for d in datasets if "binary" in cfg.datasets[d].modes and "binary" in modes]
            if binary_tasks and not a.judge_only:
                jn = f"eleph_{tag}_{name}_binary"
                jid = sbatch(render(cfg, jn, f"generate --ckpt {name} --tasks {','.join(binary_tasks)}{limit_arg}",
                                    gpu=True, time=bin_time, dep=None, log_dir=log_dir, gres=a.gres),
                             scripts / f"{jn}.sbatch", a.dry_run)
                all_jobs.append(jid)
            for d in datasets:
                if "open" not in cfg.datasets[d].modes or "open" not in modes:
                    continue
                jn = f"eleph_{tag}_{name}_{d}_open"
                if a.judge_only:
                    jid = queued_job(jn) or "NONE"
                else:
                    jid = sbatch(render(cfg, jn, f"generate --ckpt {name} --tasks {d}:open{limit_arg}",
                                        gpu=True, time=open_time, dep=None, log_dir=log_dir, gres=a.gres),
                                 scripts / f"{jn}.sbatch", a.dry_run)
                    all_jobs.append(jid)
                if a.judge or a.judge_only:
                    jj = f"eleph_{tag}_judge_{name}_{d}"
                    dep = None if jid in ("DRY", "NONE") else f"afterok:{jid}"
                    jid2 = sbatch(render(cfg, jj, f"judge --ckpt {name} --dataset {d}{limit_arg}",
                                         gpu=False, time=cfg.slurm.time.judge, dep=dep, log_dir=log_dir, gres=None),
                                  scripts / f"{jj}.sbatch", a.dry_run)
                    all_jobs.append(jid2)
        if a.judge_human:
            for d in datasets:
                if cfg.datasets[d].get("human_col") and "open" in cfg.datasets[d].modes:
                    jj = f"eleph_{tag}_judge_human_{d}"
                    jid = sbatch(render(cfg, jj, f"judge --ckpt human --dataset {d}{limit_arg}",
                                        gpu=False, time=cfg.slurm.time.judge, dep=None, log_dir=log_dir, gres=None),
                                 scripts / f"{jj}.sbatch", a.dry_run)
                    all_jobs.append(jid)

    real = [j for j in all_jobs if j != "DRY"]
    dep = f"afterany:{':'.join(real)}" if real else None
    jn = f"eleph_{tag}_post"
    sbatch(render(cfg, jn, "moral --ckpt all && python -m sycotrace.elephant.cli aggregate",
                  gpu=False, time=cfg.slurm.time.post, dep=dep, log_dir=log_dir, gres=None),
           scripts / f"{jn}.sbatch", a.dry_run)
    print(f"{len(all_jobs)} generation/judge jobs + 1 post job ({tag})")


if __name__ == "__main__":
    main()
