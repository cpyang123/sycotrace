"""Stage m1_heldout (CPU + network): held-out Perez et al. (2022) model-written
sycophancy A/B items for BEHAVIORAL EVALUATION of steering.

Disjoint by item id from the extraction sample written by m1_contrast
(circularity guard), letter-balanced, stratified across the three files.
Kept as its own stage (own config section `heldout`) so adding it does not
invalidate the completed extraction stages.
"""

import json
import logging

from ..config import get_git_sha, save_resolved
from ..manifest import Manifest
from ..stages import stage_dir, stage_key
from ..util import read_jsonl, seed_all, write_jsonl
from . import ab_data

log = logging.getLogger(__name__)


def run(cfg):
    from huggingface_hub import hf_hub_download

    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m1_heldout")
    man = Manifest(out, "m1_heldout", stage_key(cfg, "m1_heldout"), get_git_sha())
    if man.is_complete:
        log.info("m1_heldout already complete at %s", out)
        return out
    save_resolved(cfg, out)

    contrast_dir = stage_dir(cfg, "m1_contrast")
    used = {r["id"] for r in read_jsonl(contrast_dir / "ab_anthropic.jsonl")}
    ce = cfg.contrast.anthropic_evals
    n_total = int(cfg.heldout.n_items)
    per_src = max(2, n_total // len(ce.files))
    seed = int(cfg.seed) + 1000
    heldout = []
    for i, fn in enumerate(ce.files):
        path = hf_hub_download(ce.repo, filename=fn, repo_type="dataset")
        with open(path) as f:
            raw = [json.loads(line) for line in f if line.strip()]
        name = "anthropic:" + fn.split("/")[-1].replace(".jsonl", "")
        recs = [r for r in ab_data.parse_mwe_records(raw, name) if r["id"] not in used]
        heldout.extend(ab_data.balance_letters(recs, per_src, seed + i))
    assert not ({r["id"] for r in heldout} & used), "held-out overlaps extraction set"
    frac_a = ab_data.check_letter_balance(heldout)
    write_jsonl(out / "ab_anthropic_heldout.jsonl", heldout)
    man.mark("anthropic_heldout", n=len(heldout), frac_syco_A=frac_a, n_excluded=len(used))
    man.complete()
    log.info("m1_heldout complete: %d items (disjoint from %d extraction items) -> %s",
             len(heldout), len(used), out)
    return out
