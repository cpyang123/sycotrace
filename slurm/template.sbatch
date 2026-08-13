#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
{qos_line}{gres_line}{array_line}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output={log_dir}/%x-%j.out
#SBATCH --error={log_dir}/%x-%j.err
#SBATCH --signal=B:TERM@120

set -uo pipefail
echo "host=$(hostname) job=$SLURM_JOB_ID started=$(date -Is)"

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME={xtmp_root}/models
export HF_HUB_CACHE={xtmp_root}/models/hub
export TOKENIZERS_PARALLELISM=false
set -a; [ -f "{env_file}" ] && source "{env_file}"; set +a

source {venv}/bin/activate
cd {repo}

# Forward Slurm's pre-kill TERM to python; stage code flushes the current
# shard and exits cleanly so a requeue/resubmit resumes from the manifest.
child=0
trap '[ "$child" -ne 0 ] && kill -TERM "$child" 2>/dev/null' TERM

python -m sycotrace.cli {stage} --config {config} {extra_args} &
child=$!
wait "$child"
status=$?
echo "job=$SLURM_JOB_ID stage={stage} exit=$status ended=$(date -Is)"
exit $status
