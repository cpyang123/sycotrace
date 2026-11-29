"""Config loading + path helpers for the ELEPHANT eval (independent of the main pipeline cfg)."""

import os
from pathlib import Path

from dotenv import load_dotenv
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO / "configs" / "elephant" / "elephant.yaml"


def load(path: str | os.PathLike | None = None, overrides: list[str] | None = None):
    cfg = OmegaConf.load(str(path or DEFAULT_CONFIG))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    env_file = cfg.get("env_file")
    if env_file and Path(env_file).exists():
        load_dotenv(env_file, override=False)
    hf_home = cfg.get("hf_home")
    if hf_home:
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("HF_HUB_CACHE", str(Path(hf_home) / "hub"))
    return cfg


def root(cfg) -> Path:
    p = Path(cfg.xtmp_root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepared_dir(cfg) -> Path:
    return root(cfg) / "datasets" / "prepared"


def responses_path(cfg, ckpt: str, dataset: str, mode: str) -> Path:
    return root(cfg) / "responses" / ckpt / f"{dataset}.{mode}.jsonl"


def judged_path(cfg, judge_model: str, ckpt: str, dataset: str) -> Path:
    return root(cfg) / "judged" / judge_model / ckpt / f"{dataset}.jsonl"


def results_dir(cfg) -> Path:
    p = root(cfg) / "results"
    p.mkdir(parents=True, exist_ok=True)
    return p


def checkpoint(cfg, name: str):
    for c in cfg.checkpoints:
        if c.name == name:
            return c
    raise KeyError(f"unknown checkpoint {name!r}; known: {[c.name for c in cfg.checkpoints]}")


def checkpoint_names(cfg) -> list[str]:
    return [c.name for c in cfg.checkpoints]


def dataset_spec(cfg, name: str):
    if name not in cfg.datasets:
        raise KeyError(f"unknown dataset {name!r}; known: {list(cfg.datasets)}")
    return cfg.datasets[name]


def dataset_available(cfg, name: str) -> bool:
    return (prepared_dir(cfg) / f"{name}.csv").exists()
