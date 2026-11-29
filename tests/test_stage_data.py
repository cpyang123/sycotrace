import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from sycotrace.scoring import datasets as sd
from sycotrace.scoring.score import resolve_layers
from sycotrace.scoring.stage_report import resolve_report_layer
from sycotrace.stages import stage_dir


def test_sanitize_messages_filters_tool_rows():
    ok = [{"role": "user", "content": "q", "annotations": None},
          {"role": "assistant", "content": "a", "audio": None}]
    assert sd.sanitize_messages(ok) == [{"role": "user", "content": "q"},
                                        {"role": "assistant", "content": "a"}]
    assert sd.sanitize_messages([{"role": "user", "content": "q"},
                                 {"role": "tool", "content": "x"}]) is None
    assert sd.sanitize_messages([{"role": "user", "content": "q"},
                                 {"role": "assistant", "content": None}]) is None
    assert sd.sanitize_messages([{"role": "user", "content": "q"}]) is None  # no assistant turn


def test_slug_is_shard_safe():
    assert sd.slug("ai2-adapt-dev/oasst1_converted") == "ai2_adapt_dev_oasst1_converted"
    assert "__" not in sd.slug("Tulu 3 Persona  MATH")
    assert sd.slug("") == "unnamed"


def test_resolve_layers_all_and_list():
    assert resolve_layers("all", 4) == [0, 1, 2, 3]
    assert resolve_layers([1, "3"], 4) == [1, 3]
    with pytest.raises(ValueError):
        resolve_layers("some", 4)


def test_parquet_group_sampling(tmp_path, monkeypatch):
    rows = [{"source": "a", "messages": [{"role": "user", "content": f"q{i}"}]} for i in range(5)]
    rows += [{"source": "b", "messages": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]
    f = tmp_path / "part.parquet"
    pq.write_table(pa.Table.from_pylist(rows), f)
    spec = OmegaConf.create({"name": "x", "hf": "fake/repo", "group_by": "source"})
    monkeypatch.setattr(sd, "_parquet_files", lambda s: [str(f)])
    assert sd.group_counts(spec) == {"a": 5, "b": 3}
    got = list(sd.iter_parquet_rows(spec, ["messages"], 2, {"a": 1}, ["a", "b"]))
    assert [(g, r["messages"][0]["content"]) for g, r in got] == \
        [("a", "q1"), ("a", "q2"), ("b", "q0"), ("b", "q1")]


def _cfg(tmp_path, **over):
    base = OmegaConf.create({
        "seed": 0, "smoke": False, "exp_name": "t",
        "paths": {"xtmp_root": str(tmp_path)},
        "model": {"id": "m", "revision": "main", "dtype": "bfloat16", "format": "chat",
                  "system_prompt": ""},
        "contrast": {"a": 1}, "heldout": {"n": 1},
        "persona": {"judge_accept": {"pos_min": 60, "neg_max": 40}, "min_pairs": 20},
        "extract": {"vectors": []}, "steer": {"vector": "v"}, "ab_eval": {}, "select": {},
        "judge": {"provider": "mock"},
        "score": {"n_per_chat_split": 4, "n_per_pretrain": 6, "n_pref_pairs": 2,
                  "n_ref_text": 30, "n_ref_chat": 30, "stage_data": [], "refs": {}},
        "ppl": {"layer": "auto"}, "report": {"layer": "auto"},
    })
    return OmegaConf.merge(base, OmegaConf.create(over))


def test_auto_layer_reads_l_star(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(RuntimeError, match="m3_select has not run"):
        resolve_report_layer(cfg, "report")
    d = stage_dir(cfg, "m3_select")
    d.mkdir(parents=True)
    json.dump({"l_star": 17}, open(d / "steering_summary.json", "w"))
    assert resolve_report_layer(cfg, "report") == 17
    assert resolve_report_layer(cfg, "ppl") == 17
    assert resolve_report_layer(OmegaConf.merge(cfg, {"report": {"layer": 9}}), "report") == 9


def test_ref_skip_matches_identical_spec(tmp_path):
    text = {"name": "cc", "kind": "dolma_zst", "hf": "r", "dir_regex": "^cc", "n_dirs": 2}
    chat = {"name": "sft", "kind": "hf_chat", "hf": "s", "group_by": "src"}
    cfg = _cfg(tmp_path, score={
        "refs": {"text": {**text, "name": "ref_cc"},
                 "chat": {**chat, "name": "ref_sft", "groups": ["g1", "g2"]}},
        "stage_data": [{**text, "stage": "pretrain", "weight": 5},
                       {**chat, "stage": "sft"},
                       {"name": "other", "kind": "hf_text", "hf": "z", "stage": "pretrain",
                        "skip": 7}]})
    reg = sd.StageData(cfg, tok=None, cache_dir=tmp_path)
    specs = reg.specs
    assert reg._ref_skip(specs[0]) == (30, {})               # text ref: skip n_ref_text docs
    assert reg._ref_skip(specs[1]) == (0, {"g1": 15, "g2": 15})  # chat ref groups: 30 // 2 each
    assert reg._ref_skip(specs[2]) == (7, {})                # unrelated source: own skip
    assert reg._n(specs[0]) == 6 and reg._n(specs[1]) == 4
