"""Stage graph: dependency-aware content keys and output directories.

stage_key(cfg, name) = short sha of (config subset relevant to the stage,
parent stage keys, stage code version). Bump a STAGE's version when its code
changes semantics; that invalidates it and everything downstream.
"""

from dataclasses import dataclass, field
from pathlib import Path

from .config import to_container, xtmp_root
from .hashing import canonical_json, short_key


@dataclass(frozen=True)
class Stage:
    name: str
    deps: tuple[str, ...]
    cfg_sections: tuple[str, ...]  # top-level or dotted config keys hashed into the stage key
    gpu: bool
    net: bool  # needs outbound network (HF/GitHub/judge API)
    version: str
    area: str  # xtmp subdirectory for outputs
    per_model: bool = False  # namespace outputs by model slug
    extra: dict = field(default_factory=dict)


STAGES: dict[str, Stage] = {
    s.name: s
    for s in [
        Stage("m1_contrast", (), ("contrast", "model.id"), gpu=False, net=True,
              version="1", area="contrast_data"),
        Stage("m1_heldout", ("m1_contrast",), ("heldout", "model.id"), gpu=False, net=True,
              version="1", area="contrast_data"),
        Stage("m1_persona_gen", ("m1_contrast",), ("model", "persona"), gpu=True, net=True,
              version="1", area="contrast_data", per_model=True),
        Stage("m1_persona_judge", ("m1_persona_gen",), ("judge", "persona.judge_accept"),
              gpu=False, net=True, version="1", area="contrast_data", per_model=True),
        Stage("m2_extract", ("m1_contrast", "m1_persona_judge"), ("model", "extract"),
              gpu=True, net=True, version="1", area="vectors", per_model=True),
        Stage("m3_steer_gen", ("m2_extract",), ("model", "steer", "persona.min_pairs"),
              gpu=True, net=True, version="1", area="steering", per_model=True),
        Stage("m3_judge", ("m3_steer_gen",), ("judge",), gpu=False, net=True,
              version="1", area="steering", per_model=True),
        Stage("m3_ab_eval", ("m1_heldout", "m2_extract"), ("model", "steer", "ab_eval"),
              gpu=True, net=True, version="1", area="steering", per_model=True),
        Stage("m3_select", ("m3_ab_eval", "m3_judge"), ("select", "steer", "extract", "ab_eval"),
              gpu=False, net=False, version="3", area="steering", per_model=True),
        Stage("m3_ppl", ("m2_extract", "m1_heldout"), ("model", "steer", "ppl"), gpu=True,
              net=True, version="1", area="steering", per_model=True),
        Stage("m3_ppl_sweep", ("m2_extract", "m1_heldout"), ("model", "steer", "ppl_sweep"),
              gpu=True, net=True, version="1", area="steering", per_model=True),
        Stage("m4_score", ("m2_extract",), ("model", "score", "extract"), gpu=True, net=True,
              version="1", area="scores", per_model=True),
        Stage("m4_report", ("m4_score",), ("score", "report"), gpu=False, net=False,
              version="2", area="scores", per_model=True),
    ]
}

PIPELINE_ORDER = ["m1_contrast", "m1_heldout", "m1_persona_gen", "m1_persona_judge",
                  "m2_extract", "m3_ab_eval", "m3_steer_gen", "m3_judge", "m3_select", "m3_ppl",
                  "m3_ppl_sweep", "m4_score", "m4_report"]
assert set(PIPELINE_ORDER) == set(STAGES)


def _cfg_subset(cfg_dict: dict, sections: tuple[str, ...]) -> dict:
    out: dict = {"seed": cfg_dict.get("seed"), "smoke": cfg_dict.get("smoke")}
    for sec in sections:
        node: object = cfg_dict
        for part in sec.split("."):
            node = node[part] if isinstance(node, dict) and part in node else None
            if node is None:
                break
        out[sec] = node
    return out


def stage_key(cfg, name: str, _memo: dict | None = None) -> str:
    _memo = _memo if _memo is not None else {}
    if name in _memo:
        return _memo[name]
    st = STAGES[name]
    cfg_dict = to_container(cfg)
    parents = [stage_key(cfg, d, _memo) for d in st.deps]
    # Auto-layer outputs depend on selection even though scores do not.
    section = {"m4_report": "report", "m3_ppl": "ppl"}.get(name)
    if section and str(cfg_dict.get(section, {}).get("layer")) == "auto":
        parents.append(stage_key(cfg, "m3_select", _memo))
    key = short_key(canonical_json(_cfg_subset(cfg_dict, st.cfg_sections)),
                    canonical_json(parents), f"{st.name}:v{st.version}")
    _memo[name] = key
    return key


def model_slug(cfg) -> str:
    rev = str(cfg.model.revision)
    slug = str(cfg.model.id).split("/")[-1].lower()
    return slug if rev in ("main", "None") else f"{slug}@{rev}"


def stage_dir(cfg, name: str) -> Path:
    st = STAGES[name]
    key = stage_key(cfg, name)
    base = xtmp_root(cfg) / st.area
    if st.per_model:
        base = base / model_slug(cfg)
    return base / f"{name}-{key}"


def run_dir(cfg, name: str) -> Path:
    d = xtmp_root(cfg) / "runs" / f"{name}-{stage_key(cfg, name)}"
    d.mkdir(parents=True, exist_ok=True)
    return d
