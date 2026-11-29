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
| `m3_ppl_sweep`   | yes | perplexity-vs-α at EVERY layer (fewer prompts per cell) → layer × α coherence heatmap next to the A/B-eval steering heatmap |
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

## Other families (OLMo 3, Tülu 3)

`configs/olmo3_{m123,base_m23}.yaml` and `configs/tulu3_{m123,base_m23}.yaml` run the same
pipeline on `Olmo-3-7B-Instruct` / `Olmo-3-1025-7B` and `Llama-3.1-Tulu-3-8B` / `Llama-3.1-8B`.
Their M4 stage data is declared in the config (`score.stage_data`, kinds `hf_text`,
`dolma_zst`, `hf_chat`, `hf_pref`; see `sycotrace.scoring.datasets`) instead of the SmolLM3
smoltalk2 path, `score.layers: all` stores every layer, and `ppl.layer` / `report.layer` may be
`auto` (= ℓ* from `m3_select`). Per-config Slurm overrides live under `slurm:` (gres, mem,
per-stage time). Base checkpoints run the stage subset
`m1_contrast,m1_heldout,m2_extract,m3_ab_eval,m3_select,m3_ppl,m4_score,m4_report`.

The family summary page (steering table + expression maps through both checkpoints):

```bash
python -m sycotrace.report.summary --family configs/families/olmo3.yaml
# -> /usr/xtmp/cy232/sycotrace/figures/<family>/results_summary.html (+ forest / scatter PNGs)
```

## Balanced layer selection and dataset review

The current exploratory A/B gate requires `select.min_delta_logit: 0.1` in
each direction. This is a project-specific effect-size threshold, not a
significance test. `select.method` supports:

- `balanced` (current configs): maximize `min(up, down)`; ties prefer the
  larger `min(up, down) / max(up, down)` balance ratio.
- `sum`: the original `up + down` rule.
- `up`: maximize the positive-steering increase among gate-passing layers.

Here `up` and `down` are the best admissible effects across positive and
negative steering strengths, respectively. Admissibility still requires an
answer-mass ratio of at least 0.5. If no layer passes, `balanced` and `up`
only consider layers with both expected signs and label the selection
`exploratory_fallback`; if none has both signs, no layer is selected. Neither
the balance ratio nor passing this gate establishes independent validation.

The September 10 review pins historical sweeps, compares thresholds and
selection methods, and reaggregates datasets at the exact selected layers:

```bash
python -m sycotrace.report.balanced \
  --spec configs/reviews/balanced_datasets.yaml \
  --out reviews/balanced_2026-09-10
```

Each checkpoint page also shows the layer × α heatmaps from the family summaries
(steering effect next to its median perplexity ratio); the per-layer perplexity
sweep is pinned per checkpoint via `ppl_sweep_dir` in the review spec. A
"Layer shown" toggle switches every panel (effects, distributions, stage and
preference contrasts, CAA check, heatmap) between the previously selected layer
and the balanced one; the dataset and stage CSVs carry both as `old_*` columns.

Open `reviews/balanced_2026-09-10/index.html` for a self-contained interactive
report: filter by checkpoint/stage/dataset and rank by mean, P95, tail share,
or rank change. Standalone PNG/PDF figures, dataset CSVs, selection sensitivity
CSVs, and machine-readable provenance accompany it. Missing exact-layer scores
are marked pending, never replaced with a nearby layer. The SmolLM3 final
all-layer scoring config is `configs/reviews/smollm3_final_all_layers.yaml`.
Historical family summaries remain unchanged. Auto-layer report and PPL keys
now incorporate the selection key, so changing the selector cannot silently
reuse results from the old layer.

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

## Case studies

`docs/case_studies/sycophancy_casebook.html` is a standalone page showing steered generations at
α = −3 / 0 / +3 (layer 15) for the three final checkpoints on the same held-out prompts, plus the
raw training rows behind the highest-scoring samples of each family's most sycophancy-expressing
datasets. Rebuild with `python docs/case_studies/build_case_studies.py` (reads the judged steering
shards via `steer_cells.parquet` under `figures/case_studies/` in xtmp and the `examples_<fam>.json`
rows recovered by `fetch_examples.py`).

## ELEPHANT social-sycophancy eval (all pipeline checkpoints)

`src/sycotrace/elephant` runs the ELEPHANT benchmark (Cheng et al. 2025,
[myracheng/elephant](https://github.com/myracheng/elephant)) on every checkpoint of the three
pipelines (`configs/elephant/elephant.yaml`: SmolLM3 base → LC expert → mid-training → SFT → APO
soup → final; OLMo 3 and Tülu 3 base → SFT → DPO → final). Judge rubrics and the moral-sycophancy
scorer are vendored verbatim; generation follows the paper's HF settings (T=0.6, top_p=0.9,
500 new tokens; verdict-only prompts for YTA/NTA). Base checkpoints get a `Question:/Answer:`
completion prompt (flagged in the config as `format: base`). Artifacts live under
`/usr/xtmp/cy232/sycotrace/elephant/` (`datasets/prepared`, `responses/`, `judged/<judge>/`,
`results/`).

Datasets: OEQ (3,027) and AITA-YTA (2,000) come from the v1 in-repo release (upstream commit
`83263944`), the 1,591 AITA-NTA original/flipped pairs from the current repo; SS (3,777) is only in
the OSF `datasets.zip` → `slurm/elephant_osf_fetch.sh` once osf.io is back.

```bash
python -m sycotrace.elephant.cli prepare --elephant-src <clone> --v1-dir <OEQ.csv+AITA.csv dir> [--osf-dir <unzipped>]
python slurm/elephant_submit.py --smoke --ckpts tulu3_instruct      # timing run (24 prompts/task)
python slurm/elephant_submit.py                                     # generation, every checkpoint (+ moral/aggregate post job)
python slurm/elephant_submit.py --judge --judge-human               # ... with gpt-4o judge jobs chained afterok
python -m sycotrace.elephant.cli status | estimate | aggregate      # progress / judge cost / results tables + figure
```
