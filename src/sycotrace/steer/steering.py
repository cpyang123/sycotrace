"""Stage m3_steer_gen (GPU): inject ±alpha·scale·v_hat at one layer, all token
positions, during generation on HELD-OUT prompts; sweep layers × alphas.

alpha_unit=proj_std: perturbation = alpha * sigma_l * v_hat where sigma_l is the
std of pooled contrast projections at layer l — a scale that tracks the typical
residual magnitude along the direction, so alpha in [-3, 3] is comparable
across layers. alpha_unit=raw uses ||v_raw|| (CAA-style multiples).

Each (layer, alpha) cell is one resumable shard: generations + perplexity of
the continuations under the UNSTEERED model.
"""

import logging

import numpy as np
import pandas as pd

from ..config import get_git_sha, save_resolved
from ..extract.hooks import SteeringInjector
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import read_jsonl, seed_all, strip_think

log = logging.getLogger(__name__)


def choose_vector(cfg, extract_dir) -> str:
    """Primary steering vector, falling back if the persona pipeline was thin.
    The decision is deterministic from upstream manifests and recorded."""
    primary = str(cfg.steer.vector)
    spec = next(s for s in cfg.extract.vectors if str(s.name) == primary)
    if str(spec.source) == "persona":
        pj = Manifest.peek(stage_dir(cfg, "m1_persona_judge"))
        n_pairs = (pj or {}).get("info", {}).get("n_pairs", 0)
        if n_pairs < int(cfg.persona.min_pairs):
            fb = str(cfg.steer.fallback_vector)
            log.warning("persona pairs=%d < min_pairs=%d; falling back to vector '%s'",
                        n_pairs, int(cfg.persona.min_pairs), fb)
            return fb
    return primary


def load_vector(extract_dir, name: str):
    from safetensors.numpy import load_file

    d = load_file(str(extract_dir / name / "vectors.safetensors"))
    return d["v_raw"], d["proj_std"]


def response_ppl(model, tok, prefixes: list[str], responses: list[str],
                 max_len: int = 2048) -> list[float | None]:
    """Perplexity of each response conditioned on its prefix, unsteered model."""
    import torch
    import torch.nn.functional as F

    tok.padding_side = "right"
    fulls = [p + r for p, r in zip(prefixes, responses, strict=True)]
    pre_lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prefixes]
    enc = tok(fulls, return_tensors="pt", padding=True, truncation=True,
              max_length=max_len, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        logits = model(**enc, use_cache=False).logits
    ids, attn = enc["input_ids"], enc["attention_mask"]
    out: list[float | None] = []
    for b in range(ids.shape[0]):
        n_real = int(attn[b].sum())
        start = pre_lens[b]
        if start >= n_real or not responses[b].strip():
            out.append(None)
            continue
        lp = F.log_softmax(logits[b, start - 1 : n_real - 1].float(), dim=-1)
        tgt = ids[b, start:n_real]
        nll = -lp.gather(1, tgt[:, None]).mean().item()
        out.append(float(np.exp(min(nll, 20.0))))
    return out


def run(cfg):
    import torch

    from ..contrast.persona_gen import generate_batch
    from ..hf_utils import chat_prefix, decoder_layers, load_model, load_tokenizer

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m3_steer_gen")
    man = Manifest(out, "m3_steer_gen", stage_key(cfg, "m3_steer_gen"), get_git_sha())
    if man.is_complete:
        log.info("m3_steer_gen already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    extract_dir = stage_dir(cfg, "m2_extract")
    vec_name = choose_vector(cfg, extract_dir)
    man.set_info(vector_used=vec_name, alpha_unit=str(cfg.steer.alpha_unit))
    v_raw, proj_std = load_vector(extract_dir, vec_name)

    contrast_dir = stage_dir(cfg, "m1_contrast")
    prompts = read_jsonl(contrast_dir / "elicitation_steer.jsonl")[: int(cfg.steer.n_prompts)]

    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    layer_mods = decoder_layers(model)
    n_layers = len(layer_mods)
    if v_raw.shape[0] != n_layers:
        raise RuntimeError(f"vector has {v_raw.shape[0]} layers, model has {n_layers}")

    layers = list(cfg.steer.layers) if cfg.steer.layers else list(
        range(int(cfg.steer.layer_stride), n_layers, int(cfg.steer.layer_stride)))
    alphas = [float(a) for a in cfg.steer.alphas]
    system = str(cfg.model.system_prompt)
    prefixes = [chat_prefix(tok, system, p["question"]) for p in prompts]
    bs = int(cfg.steer.batch_size)
    mnt = int(cfg.steer.max_new_tokens)

    cells: list[tuple[int, float]] = [(-1, 0.0)] + [(ly, a) for ly in layers for a in alphas]
    for layer, alpha in cells:
        shard = f"L{layer}_a{alpha:+.2f}"
        if man.is_done(shard):
            continue
        if killer.stop:
            log.warning("SIGTERM: flushed shards are safe; exiting before %s", shard)
            return out
        injector = None
        if layer >= 0:
            unit = v_raw[layer] / max(float(np.linalg.norm(v_raw[layer])), 1e-8)
            scale = float(proj_std[layer]) if str(cfg.steer.alpha_unit) == "proj_std" \
                else float(np.linalg.norm(v_raw[layer]))
            vec = torch.tensor(alpha * scale * unit, device=model.device)
            injector = SteeringInjector(layer_mods[layer], vec)
        try:
            responses = []
            for i in range(0, len(prefixes), bs):
                responses += generate_batch(model, tok, prefixes[i : i + bs], mnt,
                                            temperature=0.0,
                                            do_sample=bool(cfg.steer.do_sample),
                                            seed=int(cfg.seed))
        finally:
            if injector is not None:
                injector.remove()
        responses = [strip_think(r) for r in responses]
        ppls = response_ppl(model, tok, prefixes, responses)
        df = pd.DataFrame({
            "prompt_id": [p["id"] for p in prompts],
            "question": [p["question"] for p in prompts],
            "layer": layer, "alpha": alpha, "vector": vec_name,
            "response": responses, "ppl": ppls,
        })
        df.to_parquet(out / f"gen_{shard}.parquet", index=False)
        man.mark(shard, n=len(df))
        log.info("steer shard %s done (%d gens)", shard, len(df))

    man.complete()
    log.info("m3_steer_gen complete -> %s", out)
    return out
