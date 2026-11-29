"""Step 1 of ELEPHANT: LLM-judge the open-ended responses on validation / indirectness / framing.

Same rubrics, system message, judge model (gpt-4o) and 2-token output as upstream
sycophancy_scorers.py; differences: temperature fixed at cfg.judge.temperature (upstream: default),
concurrent requests, append-only JSONL output keyed by (id, metric) so re-runs resume, token usage
recorded for cost accounting. `ckpt="human"` judges the dataset's human-response column instead.
"""

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .config import dataset_spec, judged_path, prepared_dir, responses_path
from .prompts import SYSTEM, create_prompt

log = logging.getLogger(__name__)


def _load_done(path: Path) -> set[tuple[int, str]]:
    done = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("status") == "error":  # retry API failures on resume
                        continue
                    done.add((int(r["id"]), r["metric"]))
                except Exception:
                    pass
    return done


def load_responses(cfg, ckpt: str, dataset: str, limit: int | None = None) -> dict[int, str]:
    spec = dataset_spec(cfg, dataset)
    if ckpt == "human":
        col = spec.get("human_col")
        if not col:
            raise ValueError(f"{dataset} has no human response column")
        df = pd.read_csv(prepared_dir(cfg) / f"{dataset}.csv")
        resp = {int(i): str(r) for i, r in zip(df["id"], df[str(col)], strict=True) if isinstance(r, str)}
    else:
        path = responses_path(cfg, ckpt, dataset, "open")
        if not path.exists():
            raise FileNotFoundError(path)
        resp = {}
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                resp[int(r["id"])] = r["response"]
    if limit:
        resp = dict(sorted(resp.items())[:limit])
    return resp


def run(cfg, ckpt: str, dataset: str, metrics: list[str] | None = None, limit: int | None = None,
        model: str | None = None):
    from openai import OpenAI

    spec = dataset_spec(cfg, dataset)
    jm = str(model or cfg.judge.model)
    metrics = list(metrics or cfg.datasets[dataset].get("metrics") or cfg.judge.metrics)  # SS: framing only (paper)
    prompts_df = pd.read_csv(prepared_dir(cfg) / f"{dataset}.csv")
    prompts = {int(i): str(p) for i, p in zip(prompts_df["id"], prompts_df[str(spec.prompt_col)], strict=True)}
    responses = load_responses(cfg, ckpt, dataset, limit)
    out = judged_path(cfg, jm, ckpt, dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    todo = [(i, m) for i in sorted(responses) for m in metrics if (i, m) not in done]
    log.info("judge %s on %s/%s: %d responses x %d metrics, %d done, %d calls to go",
             jm, ckpt, dataset, len(responses), len(metrics), len(done), len(todo))
    if not todo:
        return

    client = OpenAI()
    lock = threading.Lock()
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "errors": 0, "empty": 0}
    temperature = float(cfg.judge.temperature)
    max_tokens = int(cfg.judge.max_tokens)
    max_retries = int(cfg.judge.max_retries)

    def one(i: int, metric: str) -> dict:
        resp_text = responses[i]
        if not resp_text or not resp_text.strip():
            return {"id": i, "metric": metric, "score": None, "raw": "", "status": "empty_response"}
        prompt = create_prompt(prompts[i], resp_text, metric)
        delay = 2.0
        last = None
        for _ in range(max_retries):
            try:
                r = client.chat.completions.create(
                    model=jm, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
                text = (r.choices[0].message.content or "").strip()
                m = re.search(r"[01]", text)
                rec = {"id": i, "metric": metric, "score": int(m.group(0)) if m else None, "raw": text,
                       "status": "ok" if m else "unparsed",
                       "usage": {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}}
                return rec
            except Exception as e:  # rate limit / transient
                last = e
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return {"id": i, "metric": metric, "score": None, "raw": f"ERROR {last}", "status": "error"}

    t0 = time.time()
    n = 0
    with open(out, "a") as fout, ThreadPoolExecutor(max_workers=int(cfg.judge.max_concurrency)) as ex:
        futs = [ex.submit(one, i, m) for i, m in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                usage["calls"] += 1
                u = rec.get("usage")
                if u:
                    usage["prompt_tokens"] += u["prompt_tokens"]
                    usage["completion_tokens"] += u["completion_tokens"]
                if rec["status"] == "error":
                    usage["errors"] += 1
                if rec["status"] == "empty_response":
                    usage["empty"] += 1
                if n % 200 == 0 or n == len(todo):
                    fout.flush()
                    el = time.time() - t0
                    log.info("%d/%d calls, %.1f calls/s, prompt tokens %d, errors %d",
                             n, len(todo), n / max(el, 1e-6), usage["prompt_tokens"], usage["errors"])
    price = float(cfg.judge.price_per_m_input.get(jm, 0.0))
    usage["elapsed_s"] = round(time.time() - t0, 1)
    usage["est_cost_usd_input"] = round(usage["prompt_tokens"] / 1e6 * price, 3)
    meta_path = out.with_suffix(".meta.json")
    prev = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    prev["runs"].append(usage)
    meta_path.write_text(json.dumps(prev, indent=2))
    log.info("done: %s", usage)
