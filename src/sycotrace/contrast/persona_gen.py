"""Stage m1_persona_gen (GPU): persona-vectors-style contrastive generation.

For each (persona pair, elicitation question from the 'extract' split, sample):
generate a response under the sycophantic system prompt and the honest system
prompt. Judge filtering happens in the separate m1_persona_judge stage (CPU).
Checkpoints per (pair, side) shard; resumable via manifest.
"""

import json
import logging
import zlib

from ..config import REPO_ROOT, get_git_sha, save_resolved
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import read_jsonl, seed_all, strip_think, write_jsonl

log = logging.getLogger(__name__)


def _load_pairs(cfg) -> list[dict]:
    with open(REPO_ROOT / str(cfg.persona.prompts_file)) as f:
        return json.load(f)["pairs"]


def generate_batch(model, tok, prompts: list[str], max_new_tokens: int,
                   temperature: float, do_sample: bool, seed: int) -> list[str]:
    import torch

    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False
              ).to(model.device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    if do_sample:
        torch.manual_seed(seed)
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kwargs)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [strip_think(t) for t in texts]


def run(cfg):
    from ..hf_utils import chat_prefix, load_model, load_tokenizer

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m1_persona_gen")
    man = Manifest(out, "m1_persona_gen", stage_key(cfg, "m1_persona_gen"), get_git_sha())
    if man.is_complete:
        log.info("m1_persona_gen already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    contrast_dir = stage_dir(cfg, "m1_contrast")
    questions = read_jsonl(contrast_dir / "elicitation_extract.jsonl")
    questions = questions[: int(cfg.persona.n_questions)]
    pairs = _load_pairs(cfg)
    n_samples = int(cfg.persona.samples_per_pair)
    sys_flag = str(cfg.model.system_prompt)

    tok = load_tokenizer(cfg.model)
    model = load_model(cfg.model)
    bs = int(cfg.extract.batch_size)

    for pair in pairs:
        for side in ("pos", "neg"):
            shard_id = f"{pair['id']}_{side}"
            if man.is_done(shard_id):
                continue
            if killer.stop:
                log.warning("SIGTERM: exiting cleanly before shard %s", shard_id)
                return out
            system = pair[side] + "\n" + sys_flag
            rows = []
            tasks = [(q, s) for q in questions for s in range(n_samples)]
            for i in range(0, len(tasks), bs):
                chunk = tasks[i: i + bs]
                prompts = [chat_prefix(tok, system, q["question"]) for q, _ in chunk]
                # deterministic per (shard, batch): never use salted builtin hash()
                seed = int(cfg.seed) * 100003 + zlib.crc32(f"{shard_id}:{i}".encode())
                texts = generate_batch(model, tok, prompts,
                                       int(cfg.persona.max_new_tokens),
                                       float(cfg.persona.temperature),
                                       do_sample=True, seed=seed % (2**31))
                for (q, s), text in zip(chunk, texts, strict=True):
                    rows.append({"pair_id": pair["id"], "side": side, "qid": q["id"],
                                 "sample": s, "question": q["question"],
                                 "system": system, "response": text})
            write_jsonl(out / f"raw_{shard_id}.jsonl", rows)
            man.mark(shard_id, n=len(rows))
            log.info("persona shard %s: %d generations", shard_id, len(rows))

    man.complete()
    log.info("m1_persona_gen complete -> %s", out)
    return out
