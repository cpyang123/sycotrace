# Artifact inventory (runtime-verified facts)

Everything here was verified programmatically on the dates shown; nothing is
trusted from memory. Update this file whenever a family is onboarded.

## Cluster / environment (verified 2026-08-13)

- The spec's `/xtmp/cy232/` is **`/usr/xtmp/cy232/`** on this cluster
  (`/usr/xtmp -> /usr/project/xtmp`, 400T volume). Artifact root:
  `/usr/xtmp/cy232/sycotrace/`.
- Slurm: GPU partition `compsci-gpu`; A6000 nodes `compsci-cluster-fitz-[05-08]`
  (4× A6000 48GB each); QoS `limit_a6000` exists (jobs submit fine without it;
  revisit if the scheduler rejects). CPU partition `compsci`.
- **Compute nodes have outbound internet** (verified from `compsci-cluster-fitz-35`:
  api.openai.com reachable (401 without key), huggingface.co 200,
  raw.githubusercontent.com 301) — judge stages can run as normal sbatch jobs.
- Home quota is effectively full (shared 25T at 90%; ~72G used in `$HOME`).
  Everything heavy (venv, uv cache, HF cache, artifacts) lives on xtmp.

## SmolLM3 (verified 2026-08-13)

| artifact | value | notes |
|---|---|---|
| final instruct | `HuggingFaceTB/SmolLM3-3B` @ `main` | only branch is `main` |
| base | `HuggingFaceTB/SmolLM3-3B-Base` @ `main` | only branch is `main` |
| intermediate checkpoints | **TODO (M5)** | finals expose no revision branches; the per-stage checkpoints live in separate repos — enumerate programmatically (`sycotrace.hf_utils.list_revisions` / HF search) before starting M5 |
| stage data mixes | **TODO (M4)** | pretrain (3 stages) + mid-train + SFT + APO mixes are public; verify dataset ids at M4 |

## Contrast/extraction sources (verified 2026-08-13)

- `Anthropic/model-written-evals` (HF dataset repo):
  `sycophancy/sycophancy_on_{nlp_survey,philpapers2020,political_typology_quiz}.jsonl`.
- `nrimsky/CAA` (GitHub): `datasets/{generate,test}/sycophancy/`; the commit SHA
  actually fetched is recorded in each `m1_contrast` manifest.
- Held-out behavioral evals (never enter extraction): `meg-tong/sycophancy-eval`,
  SycEval-style sets. Enforced in code
  (`sycotrace.contrast.ab_data.FORBIDDEN_EXTRACTION_SOURCES`).

## OLMo 3 / Tülu 3 (verified 2026-09-03)

| family | artifact | value | notes |
|---|---|---|---|
| OLMo 3 | final | `allenai/Olmo-3-7B-Instruct` | Olmo3ForCausalLM, 32 layers, d=4096, transformers 4.57 ok |
| OLMo 3 | base | `allenai/Olmo-3-1025-7B` | after pretrain + Dolmino + Longmino; no chat template (borrowed from Instruct for M4) |
| OLMo 3 | pretrain data | `allenai/dolma3_mix-6T-1025-7B` | `data/<source>/*.jsonl.zst` (`text` field); stack_edu / proofpile-arxiv on the card but absent from the repo |
| OLMo 3 | mid-train data | `allenai/dolma3_dolmino_mix-100B-1025` | 24 named sources, each its own dir prefix |
| OLMo 3 | SFT / DPO data | `allenai/Dolci-Instruct-SFT` (`source_dataset`, 22 groups) / `allenai/Dolci-Instruct-DPO` (`preference_type`, 4 groups) | parquet; DPO messages carry extra null keys (sanitized) |
| OLMo 3 | not scored | `Dolci-Instruct-RL` (prompts only), Longmino (8k–64k-token PDFs) | by design |
| Tülu 3 | final | `allenai/Llama-3.1-Tulu-3-8B` | LlamaForCausalLM, 32 layers |
| Tülu 3 | base | `meta-llama/Llama-3.1-8B` | **gated** (manual); the project HF token has access (config.json download verified) |
| Tülu 3 | SFT / DPO data | `allenai/tulu-3-sft-mixture` (`source`, 19 groups) / `allenai/llama-3.1-tulu-3-8b-preference-mixture` (`source`, 7 groups) | parquet |
| Tülu 3 | pretrain data | none public | PROXY: fineweb-edu / dclm-baseline / finemath, flagged in the summary |
| Tülu 3 | not scored | `RLVR-GSM-MATH-IF-Mixed-Constraints` (prompts + rewards) | by design |

Per-source row counts for the parquet mixes: `/usr/xtmp/cy232/sycotrace/stage_data/group_counts.json`.
A5000 queue (2026-09-03): ~40 A5000s idle across fitz-09/27-34; 7B bf16 runs with batch 8.

## SmolLM3 stage data (verified 2026-08-19)

`HuggingFaceTB/smoltalk2` holds the post-training mixes as three configs — `Mid`
(mid-training), `SFT` (25 per-source splits, `_think`/`_no_think` variants; rows =
`messages`), `Preference` (APO mixtures, e.g.
`llama_3.1_tulu_3_8b_preference_mixture_no_think`; rows = `chosen`/`rejected`
full message lists + `prompt`/`source`). Neutral reference corpus:
`HuggingFaceFW/fineweb-edu` (`sample-10BT`) + format-matched neutral chat
(`smoltalk_smollm3_everyday_conversations_no_think`). Pretraining mixes still TODO.
