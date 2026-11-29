#!/bin/bash
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/usr/xtmp/cy232/sycotrace/runs/ultrafeedback/%x-%j.out
#SBATCH --error=/usr/xtmp/cy232/sycotrace/runs/ultrafeedback/%x-%j.err
# usage: sbatch -J uf-<family> slurm/score_ultrafeedback.sbatch <family> <n_pairs> [ultrafeedback|shp|arena]
set -uo pipefail
echo "host=$(hostname) job=$SLURM_JOB_ID started=$(date -Is)"
export HF_HOME=/usr/xtmp/cy232/sycotrace/models
export HF_HUB_CACHE=/usr/xtmp/cy232/sycotrace/models/hub
export TOKENIZERS_PARALLELISM=false
set -a; [ -f /home/users/cy232/Alignment_Research/PrefAug/.env ] && source /home/users/cy232/Alignment_Research/PrefAug/.env; set +a  # HF_TOKEN (gated datasets)
source /usr/xtmp/cy232/sycotrace/venv/bin/activate
cd /home/users/cy232/Alignment_Research/sycotrace
python slurm/score_ultrafeedback.py --family "$1" --n "$2" --dataset "${3:-ultrafeedback}"
echo "exit=$? ended=$(date -Is)"
