#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
{gres_line}{dep_line}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output={log_dir}/%x-%j.out
#SBATCH --error={log_dir}/%x-%j.err
#SBATCH --signal=B:TERM@120

set -uo pipefail
echo "host=$(hostname) job=$SLURM_JOB_ID started=$(date -Is)"
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME={hf_home}
export HF_HUB_CACHE={hf_home}/hub
export HF_HUB_OFFLINE={hf_offline}
export TOKENIZERS_PARALLELISM=false
set -a; [ -f "{env_file}" ] && source "{env_file}"; set +a
source {venv}/bin/activate
cd {repo}

child=0
trap '[ "$child" -ne 0 ] && kill -TERM "$child" 2>/dev/null' TERM
python -m sycotrace.elephant.cli --config {config} {command} &
child=$!
wait "$child"
status=$?
echo "job=$SLURM_JOB_ID exit=$status ended=$(date -Is)"
exit $status
