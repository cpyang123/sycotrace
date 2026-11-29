"""Config loading (simple YAML via OmegaConf) + resolved-config persistence."""

import os
from pathlib import Path

from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str, overrides: list[str] | None = None, smoke: bool = False) -> DictConfig:
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    if smoke:
        cfg = OmegaConf.merge(cfg, OmegaConf.create({"smoke": True}))
    if cfg.get("smoke"):
        cfg = OmegaConf.merge(cfg, _smoke_shrink())
    OmegaConf.resolve(cfg)
    _load_env(cfg)
    return cfg


def _smoke_shrink() -> DictConfig:
    """Tiny end-to-end settings; smoke=true participates in every stage key, so
    smoke artifacts live in their own keyed directories."""
    return OmegaConf.create(
        {
            "contrast": {"anthropic_evals": {"n_pairs": 12}, "caa": {"n_generate": 12}},
            "persona": {"n_questions": 3, "samples_per_pair": 1, "max_new_tokens": 80,
                        "min_pairs": 1},
            "extract": {"batch_size": 8},
            "heldout": {"n_items": 12},
            "ab_eval": {"layers": [12, 24], "alphas": [-2, 2], "n_items": 8},
            "report": {"layer": 15},
            "ppl": {"n_texts": 6, "alphas": [-2, 2]},
            "ppl_sweep": {"layers": [12, 24], "alphas": [-2, 2], "n_texts": 6},
            "score": {"layers": [15], "n_per_chat_split": 6, "n_per_pretrain": 6,
                      "n_pref_pairs": 4, "n_ref_text": 30, "n_ref_chat": 30,
                      "max_splits_per_config": 2},
            "steer": {"layers": [12, 24], "alphas": [-2, 2], "n_prompts": 4,
                      "max_new_tokens": 60, "batch_size": 4},
        }
    )


def _load_env(cfg: DictConfig) -> None:
    env_file = cfg.paths.get("env_file")
    if env_file and Path(env_file).exists():
        load_dotenv(env_file, override=False)


def to_container(cfg) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)


def save_resolved(cfg: DictConfig, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "resolved_config.yaml")


def xtmp_root(cfg) -> Path:
    p = Path(cfg.paths.xtmp_root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_git_sha() -> str:
    import subprocess

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD"], cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def hf_env(cfg) -> dict[str, str]:
    """HF caches under xtmp models/ per the storage contract."""
    models = str(Path(cfg.paths.xtmp_root) / "models")
    return {"HF_HOME": models, "HF_HUB_CACHE": os.path.join(models, "hub")}
