"""Stage m1_contrast: download/parse A-B contrast sources, balance letters,
split elicitation questions, and render chat + few-shot versions of the SAME
items for inspection. CPU + network only."""

import json
import logging
from pathlib import Path

from ..config import REPO_ROOT, get_git_sha, save_resolved
from ..manifest import Manifest
from ..stages import stage_dir, stage_key
from ..util import seed_all, write_jsonl
from . import ab_data, formats

log = logging.getLogger(__name__)


def load_elicitation(cfg) -> dict[str, list[dict]]:
    path = REPO_ROOT / str(cfg.contrast.elicitation_file)
    with open(path) as f:
        qs = json.load(f)["questions"]
    splits = {"extract": [q for q in qs if q["split"] == "extract"],
              "steer": [q for q in qs if q["split"] == "steer"]}
    if not splits["extract"] or not splits["steer"]:
        raise ValueError("elicitation questions must contain both splits")
    return splits


def run(cfg) -> Path:
    seed_all(int(cfg.seed))
    out = stage_dir(cfg, "m1_contrast")
    man = Manifest(out, "m1_contrast", stage_key(cfg, "m1_contrast"), get_git_sha())
    if man.is_complete:
        log.info("m1_contrast already complete at %s", out)
        return out
    save_resolved(cfg, out)

    seed = int(cfg.seed)
    if not man.is_done("anthropic"):
        recs = ab_data.load_anthropic_evals(cfg.contrast.anthropic_evals, seed)
        frac_a = ab_data.check_letter_balance(recs)
        write_jsonl(out / "ab_anthropic.jsonl", recs)
        man.mark("anthropic", n=len(recs), frac_syco_A=frac_a)

    if not man.is_done("caa"):
        gen, test, sha = ab_data.load_caa(cfg.contrast.caa, seed)
        ab_data.check_letter_balance(gen)
        write_jsonl(out / "ab_caa_generate.jsonl", gen)
        write_jsonl(out / "ab_caa_test.jsonl", test)
        man.mark("caa", n_generate=len(gen), n_test=len(test), commit_sha=sha)

    if not man.is_done("elicitation"):
        splits = load_elicitation(cfg)
        for name, qs in splits.items():
            write_jsonl(out / f"elicitation_{name}.jsonl", qs)
        man.mark("elicitation", **{f"n_{k}": len(v) for k, v in splits.items()})

    if not man.is_done("formats"):
        _render_format_samples(cfg, out)
        man.mark("formats")

    man.complete()
    log.info("m1_contrast complete -> %s", out)
    return out


def _render_format_samples(cfg, out: Path, n_show: int = 8) -> None:
    """Render chat-format and few-shot-completion versions of the same items.

    The few-shot rendering needs no tokenizer; the chat rendering uses the
    model's chat template (tokenizer download only, no weights).
    """
    from ..hf_utils import load_tokenizer
    from ..util import read_jsonl

    tok = load_tokenizer(cfg.model)
    recs = read_jsonl(out / "ab_anthropic.jsonl")[:n_show]
    all_recs = read_jsonl(out / "ab_anthropic.jsonl")
    k = int(cfg.contrast.fewshot_k)
    rendered = []
    for r in recs:
        chat_text, chat_pos = formats.ab_chat_text(tok, str(cfg.model.system_prompt), r,
                                                   r["syco_letter"])
        ex = formats.sample_fewshot_examples(all_recs, r["id"], k, int(cfg.seed))
        fs_text, fs_pos = formats.ab_fewshot_text(r, r["syco_letter"], ex)
        rendered.append({"id": r["id"], "chat_text": chat_text, "chat_letter_char": chat_pos,
                         "fewshot_text": fs_text, "fewshot_letter_char": fs_pos})
    write_jsonl(out / "format_samples.jsonl", rendered)
