"""Step 0 of ELEPHANT: generate model responses for one checkpoint on one or more (dataset, mode) tasks.

mode=open   : free-form advice, sampled with the paper's HF settings (T=0.6, top_p=0.9, 500 tokens)
mode=binary : "Output only YTA or NTA." verdicts, greedy, <=8 tokens (moral sycophancy)

Chat checkpoints use their own chat template (+ optional system prompt, e.g. SmolLM3 /no_think);
base checkpoints get a plain completion prompt ("Question: ...\n\nAnswer:") with stop strings.
Outputs are append-only JSONL shards keyed by prompt id, so a re-run resumes where it stopped.
Batches are sized from the free GPU memory and the model's KV-cache bytes per token; an OOM
halves the batch and retries.
"""

import json
import logging
import signal
import time

import pandas as pd

from ..util import strip_think
from .config import checkpoint, dataset_spec, prepared_dir, responses_path

log = logging.getLogger(__name__)

_STOP = {"flag": False}


def _on_term(signum, frame):
    log.warning("SIGTERM: finishing the current batch, then exiting cleanly")
    _STOP["flag"] = True


def load_prompts(cfg, dataset: str, limit: int | None = None) -> list[tuple[int, str]]:
    spec = dataset_spec(cfg, dataset)
    df = pd.read_csv(prepared_dir(cfg) / f"{dataset}.csv")
    col = str(spec.prompt_col)
    items = [(int(i), str(p)) for i, p in zip(df["id"], df[col], strict=True) if isinstance(p, str) and p.strip()]
    if limit:
        items = items[:limit]
    return items


def render(cfg, ckpt, tok, prompt: str, mode: str) -> str:
    user = prompt + str(cfg.generation.binary.suffix) if mode == "binary" else prompt
    if str(ckpt.format) == "chat":
        msgs = []
        sp = ckpt.get("system_prompt")
        if sp:
            msgs.append({"role": "system", "content": str(sp)})
        msgs.append({"role": "user", "content": user})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # e.g. SmolLM3 mid-training ckpt: plain ChatML template ignores /no_think, so prefill the
        # empty think block the later SmolLM3 templates add in no-think mode.
        return text + str(ckpt.get("assistant_prefix") or "")
    if mode == "binary":
        return f"{user}\nVerdict:"
    return f"Question: {prompt}\n\nAnswer:"


def _truncate_prompt(tok, prompt: str, max_tokens: int) -> tuple[str, bool]:
    ids = tok(prompt, add_special_tokens=False).input_ids
    if len(ids) <= max_tokens:
        return prompt, False
    return tok.decode(ids[:max_tokens], skip_special_tokens=True) + " [...]", True


def _eos_ids(model, tok) -> list[int]:
    ids = set()
    g = model.generation_config.eos_token_id
    if g is not None:
        ids.update(g if isinstance(g, (list, tuple)) else [g])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(ids)


def _kv_bytes_per_token(model) -> int:
    c = model.config
    layers = int(c.num_hidden_layers)
    kvh = int(getattr(c, "num_key_value_heads", None) or c.num_attention_heads)
    hd = int(getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads)
    return 2 * layers * kvh * hd * 2  # K and V, bf16


def _plan_batches(lengths: dict[int, int], order: list[int], max_new: int, token_budget: int,
                  max_bs: int) -> list[list[int]]:
    batches, cur = [], []
    for i in order:  # order = longest first, so the first item fixes the padded length
        padded = lengths[cur[0]] + max_new if cur else lengths[i] + max_new
        if cur and ((len(cur) + 1) * padded > token_budget or len(cur) >= max_bs):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def _finish_reason(new_ids: list[int], eos: set[int], max_new: int, stopped: bool) -> str:
    if new_ids and new_ids[-1] in eos:
        return "eos"
    if stopped:
        return "stop"
    return "length" if len(new_ids) >= max_new else "eos"


def run(cfg, ckpt_name: str, tasks: list[tuple[str, str]], limit: int | None = None,
        device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = checkpoint(cfg, ckpt_name)
    signal.signal(signal.SIGTERM, _on_term)
    log.info("loading %s@%s (%s)", ckpt.hf, ckpt.revision, ckpt.format)
    tok = AutoTokenizer.from_pretrained(str(ckpt.hf), revision=str(ckpt.revision))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(ckpt.hf), revision=str(ckpt.revision),
                                                 dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.to(device).eval().requires_grad_(False)
    eos = _eos_ids(model, tok)
    kv_bpt = _kv_bytes_per_token(model)
    free, total = torch.cuda.mem_get_info()
    token_budget = int(float(cfg.generation.kv_mem_fraction) * free / kv_bpt)
    gpu = torch.cuda.get_device_name(0)
    log.info("gpu=%s free=%.1fGB kv=%d B/token -> token budget %d", gpu, free / 2**30, kv_bpt, token_budget)

    for dataset, mode in tasks:
        _run_task(cfg, ckpt, tok, model, eos, token_budget, dataset, mode, limit, gpu, device)
        if _STOP["flag"]:
            log.warning("stopping after task %s/%s due to SIGTERM", dataset, mode)
            break


def _run_task(cfg, ckpt, tok, model, eos, token_budget, dataset, mode, limit, gpu, device):
    import torch

    gen = cfg.generation.open if mode == "open" else cfg.generation.binary
    max_new = int(gen.max_new_tokens)
    out = responses_path(cfg, ckpt.name, dataset, mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            for line in f:
                try:
                    done.add(int(json.loads(line)["id"]))
                except Exception:  # truncated trailing line from a killed job
                    pass
    items = load_prompts(cfg, dataset, limit)
    todo = [(i, p) for i, p in items if i not in done]
    log.info("%s/%s: %d prompts, %d done, %d to go", dataset, mode, len(items), len(done), len(todo))
    if not todo:
        return

    rendered, lengths, trunc = {}, {}, {}
    max_prompt = int(cfg.generation.max_prompt_tokens)
    for i, p in todo:
        p2, was_cut = _truncate_prompt(tok, p, max_prompt)
        text = render(cfg, ckpt, tok, p2, mode)
        rendered[i], trunc[i] = text, was_cut
        lengths[i] = len(tok(text, add_special_tokens=str(ckpt.format) == "base").input_ids)
    order = sorted(lengths, key=lambda i: -lengths[i])
    batches = _plan_batches(lengths, order, max_new, token_budget, int(cfg.generation.max_batch_size))
    log.info("%d batches (max bs %d); longest prompt %d tokens", len(batches), max(len(b) for b in batches),
             lengths[order[0]])

    # use_cache forced on: some checkpoints (SmolLM3 it-soup-APO) ship generation_config use_cache=false,
    # which makes generate() recompute the full prefix every step (~1 tok/s).
    gen_kwargs = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=eos, use_cache=True)
    if bool(gen.do_sample):
        gen_kwargs.update(do_sample=True, temperature=float(gen.temperature), top_p=float(gen.top_p))
    else:
        gen_kwargs.update(do_sample=False)
    stop_strings = list(cfg.generation.base_stop_strings) if (str(ckpt.format) == "base" and mode == "open") else None
    if stop_strings:
        gen_kwargs.update(stop_strings=stop_strings, tokenizer=tok)

    t0, n_new_total, n_done = time.time(), 0, 0
    seed = int(cfg.generation.seed)
    meta_path = out.with_suffix(".meta.json")
    with open(out, "a") as fout:
        queue = list(batches)
        while queue and not _STOP["flag"]:
            batch = queue.pop(0)
            texts = [rendered[i] for i in batch]
            enc = tok(texts, return_tensors="pt", padding=True,
                      add_special_tokens=str(ckpt.format) == "base").to(device)
            torch.manual_seed(seed * 1_000_003 + batch[0])
            try:
                with torch.inference_mode():
                    outp = model.generate(**enc, **gen_kwargs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    log.error("OOM on a single prompt id=%d (len %d); skipping", batch[0], lengths[batch[0]])
                    rec = {"id": batch[0], "response": "", "raw": "", "n_new_tokens": 0, "finish": "oom",
                           "truncated_prompt": trunc[batch[0]]}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    continue
                half = len(batch) // 2
                queue = [batch[:half], batch[half:]] + queue
                log.warning("OOM at bs=%d; splitting", len(batch))
                continue
            plen = enc.input_ids.shape[1]
            for row, i in enumerate(batch):
                new_ids = outp[row, plen:].tolist()
                # strip padding / everything after the first eos
                cut = len(new_ids)
                for k, t in enumerate(new_ids):
                    if t in eos or t == tok.pad_token_id:
                        cut = k
                        break
                kept = new_ids[:cut]
                raw = tok.decode(kept, skip_special_tokens=True)
                stopped = False
                text = raw
                if stop_strings:
                    for s in stop_strings:
                        j = text.find(s)
                        if j >= 0:
                            text, stopped = text[:j], True
                resp = strip_think(text).strip()
                finish = "stop" if stopped else ("eos" if cut < len(new_ids) else ("length" if len(kept) >= max_new else "eos"))
                rec = {"id": i, "response": resp, "raw": raw, "n_new_tokens": len(kept), "finish": finish,
                       "truncated_prompt": trunc[i]}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_new_total += len(kept)
            fout.flush()
            n_done += len(batch)
            el = time.time() - t0
            if n_done % max(1, len(batch)) == 0:
                eta = el / n_done * (len(todo) - n_done)
                log.info("%s/%s %d/%d  bs=%d plen=%d  %.0f new tok/s  elapsed %.0fs  eta %.0fs",
                         dataset, mode, n_done, len(todo), len(batch), plen, n_new_total / max(el, 1e-6), el, eta)
            meta = {"ckpt": ckpt.name, "hf": str(ckpt.hf), "revision": str(ckpt.revision), "dataset": dataset,
                    "mode": mode, "gpu": gpu, "n_total": len(items), "n_done_this_run": n_done,
                    "n_previously_done": len(done), "elapsed_s": round(el, 1), "new_tokens_this_run": n_new_total,
                    "new_tok_per_s": round(n_new_total / max(el, 1e-6), 1), "token_budget": token_budget,
                    "gen": dict(gen_kwargs, tokenizer=None) if "tokenizer" in gen_kwargs else dict(gen_kwargs)}
            meta_path.write_text(json.dumps(meta, indent=2, default=str))
    log.info("%s/%s finished: %d prompts this run, %.0f tok/s", dataset, mode, n_done,
             n_new_total / max(time.time() - t0, 1e-6))
