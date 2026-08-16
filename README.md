# sycotrace

Tracing when and where sycophancy enters open-pipeline language models by
extracting a sycophancy direction in activation space (Chen et al. 2025 persona
vectors; Rimsky et al. 2023 CAA) and scoring each training stage's data along it.

The repo holds **code and small configs only**. All heavy artifacts live under
`/usr/xtmp/cy232/sycotrace/` (`models/`, `contrast_data/`, `vectors/`, `scores/`,
`refstats/`, `runs/`, `figures/`, `finetunes/`, `judge_cache/`). The spec's
`/xtmp/...` path is `/usr/xtmp/...` on this cluster (symlink to
`/usr/project/xtmp`).

## Setup

```bash
export PATH="$HOME/.local/bin:$PATH"                      # uv
export UV_CACHE_DIR=/usr/xtmp/cy232/sycotrace/uv_cache    # keep caches off home quota
export UV_PROJECT_ENVIRONMENT=/usr/xtmp/cy232/sycotrace/venv
uv sync
source /usr/xtmp/cy232/sycotrace/venv/bin/activate
```

Secrets (`OPENAI_API_KEY` for the judge, `HF_TOKEN`) are read from the env file
configured at `paths.env_file` (defaults to `../PrefAug/.env`); nothing secret is
stored in this repo.

## Pipeline stages (M1–M3)

| stage            | GPU | what it does |
|------------------|-----|--------------|
| `m1_contrast`    | no  | download + parse Perez et al. 2022 (Anthropic model-written) sycophancy evals and CAA generate/test splits; letter-balance; render chat + few-shot formats; split elicitation questions |
| `m1_heldout`     | no  | item-disjoint, letter-balanced held-out sample of the Perez A/B items for behavioral evaluation |
| `m1_persona_gen` | yes | persona-vectors-style generation: contrastive system prompts × elicitation questions |
| `m1_persona_judge` | no | LLM-judge grades generated responses; keeps clean contrastive pairs |
| `m2_extract`     | yes | residual-stream capture at every layer; answer-token and response-mean readouts; mean-difference vectors + diagnostics |
| `m3_ab_eval`     | yes | **primary eval**: steer × every layer × α, teacher-force "(A"/"(B" on held-out Perez items → P(sycophantic answer) and answer-mass (coherence proxy); judge-free |
| `m3_steer_gen`   | yes | secondary: open-ended steering sweep on held-out elicitation prompts; perplexity coherence |
| `m3_judge`       | no  | secondary: LLM-judge scores steered generations (sycophancy + coherence) |
| `m3_select`      | no  | applies the bidirectional steering **gate** on the Perez A/B eval, selects ℓ*, reports cosine with the independent second vector; folds in the judge sweep if complete |

Primary sycophancy vector: `anthropic_ab` — mean difference at the answer token between the
sycophantic (`answer_matching_behavior`) and non-sycophantic letter on Perez et al. 2022 items.
Independent replication vector: `caa_ab`. Persona-generated `persona_response_mean` is kept as
a diagnostic.

Run any stage directly:

```bash
python -m sycotrace.cli m1_contrast --config configs/smollm3_m123.yaml
python -m sycotrace.cli status --config configs/smollm3_m123.yaml   # no GPU needed
```

## Slurm

```bash
python slurm/submit.py --config configs/smollm3_m123.yaml --pipeline --dry-run   # print sbatch commands
python slurm/submit.py --config configs/smollm3_m123.yaml --stages m2_extract    # single stage
python slurm/submit.py --config configs/smollm3_m123.yaml --pipeline             # full chain (afterok)
python slurm/submit.py ... --smoke                                               # tiny end-to-end smoke run
```

Every job writes stdout/err and its resolved config to
`/usr/xtmp/cy232/sycotrace/runs/<stage>-<key>/`; job name = stage + config hash.

## Resumability contract

Each stage's outputs are keyed by a hash of (resolved config subset + upstream
stage keys + stage code version). Outputs are written as shards plus a
`manifest.json` of completed shard ids; on restart a stage skips completed
shards. A config change produces a new keyed directory — results from different
hashes are never mixed. Jobs trap SIGTERM (Slurm sends it 120 s before kill),
flush the current shard, and exit cleanly, so requeue/resubmit just works.

## Claims discipline

- Mode **M1 (expression)** results are worded "data *expresses* the sycophancy
  representation" — never "causes".
- Mode **M2 (pressure)** / M6b results are worded "*exerts pressure* / induces
  the behavior".
- Behavioral eval sets (sycophancy-eval, SycEval-style) are held out from
  extraction entirely (enforced by the forbidden-source check in M1).

## Tests / lint

```bash
uv run pytest
uv run ruff check src tests
```
