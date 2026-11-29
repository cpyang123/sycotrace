#!/bin/bash
#SBATCH --job-name=balanced-dataset-review
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/users/cy232/Alignment_Research/sycotrace/reviews/balanced_2026-09-10/refresh-%j.out
#SBATCH --error=/home/users/cy232/Alignment_Research/sycotrace/reviews/balanced_2026-09-10/refresh-%j.err
set -euo pipefail
export MPLCONFIGDIR=/tmp/sycotrace-mpl-${SLURM_JOB_ID}
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
cd /home/users/cy232/Alignment_Research/sycotrace
/usr/xtmp/cy232/sycotrace/venv/bin/python -m sycotrace.report.balanced \
  --spec configs/reviews/balanced_datasets.yaml \
  --out reviews/balanced_2026-09-10 --require-complete
