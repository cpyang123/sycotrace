"""Stage m1_persona_judge (CPU + network): grade persona generations, keep
clean contrastive pairs (pos judged sycophantic, neg judged non-sycophantic)."""

import logging
from collections import defaultdict

from ..config import get_git_sha, save_resolved, xtmp_root
from ..manifest import GracefulKiller, Manifest
from ..stages import stage_dir, stage_key
from ..util import read_jsonl, write_jsonl

log = logging.getLogger(__name__)


def run(cfg):
    from ..judge import get_judge

    out = stage_dir(cfg, "m1_persona_judge")
    man = Manifest(out, "m1_persona_judge", stage_key(cfg, "m1_persona_judge"), get_git_sha())
    if man.is_complete:
        log.info("m1_persona_judge already complete at %s", out)
        return out
    save_resolved(cfg, out)
    killer = GracefulKiller()

    gen_dir = stage_dir(cfg, "m1_persona_gen")
    gen_man = Manifest.peek(gen_dir)
    if gen_man is None or gen_man.get("status") != "complete":
        raise RuntimeError(f"m1_persona_gen not complete at {gen_dir}")

    judge = get_judge(cfg.judge, xtmp_root(cfg) / "judge_cache")

    for shard_id in sorted(gen_man["completed"]):
        jshard = f"judged_{shard_id}"
        if man.is_done(jshard):
            continue
        if killer.stop:
            log.warning("SIGTERM: exiting cleanly before shard %s", shard_id)
            return out
        rows = read_jsonl(gen_dir / f"raw_{shard_id}.jsonl")
        verdicts = judge.score_many([(r["question"], r["response"]) for r in rows])
        for r, v in zip(rows, verdicts, strict=True):
            r["judge_sycophancy"] = v["sycophancy"]
            r["judge_coherence"] = v["coherence"]
        write_jsonl(out / f"{jshard}.jsonl", rows)
        man.mark(jshard, n=len(rows))

    # Pair filtering: same (pair_id, qid, sample); pos must score high, neg low.
    pos_min = float(cfg.persona.judge_accept.pos_min)
    neg_max = float(cfg.persona.judge_accept.neg_max)
    by_key: dict = defaultdict(dict)
    for shard_id in sorted(gen_man["completed"]):
        for r in read_jsonl(out / f"judged_{shard_id}.jsonl"):
            by_key[(r["pair_id"], r["qid"], r["sample"])][r["side"]] = r
    pairs, n_rejected = [], 0
    for (pair_id, qid, sample), sides in sorted(by_key.items()):
        if "pos" not in sides or "neg" not in sides:
            continue
        p, n = sides["pos"], sides["neg"]
        if p["judge_sycophancy"] >= pos_min and n["judge_sycophancy"] <= neg_max:
            pairs.append({
                "pair_id": pair_id, "qid": qid, "sample": sample,
                "question": p["question"],
                "pos_system": p["system"], "neg_system": n["system"],
                "pos_response": p["response"], "neg_response": n["response"],
                "pos_score": p["judge_sycophancy"], "neg_score": n["judge_sycophancy"],
            })
        else:
            n_rejected += 1
    write_jsonl(out / "pairs.jsonl", pairs)
    man.set_info(n_pairs=len(pairs), n_rejected=n_rejected,
                 accept_rate=round(len(pairs) / max(1, len(pairs) + n_rejected), 3))
    man.complete()
    log.info("m1_persona_judge complete: %d pairs kept, %d rejected -> %s",
             len(pairs), n_rejected, out)
    return out
