import pytest
from omegaconf import OmegaConf

from sycotrace.hashing import canonical_json, short_key
from sycotrace.manifest import Manifest
from sycotrace.stages import stage_key


def _cfg(**over):
    base = OmegaConf.create({
        "seed": 0, "smoke": False,
        "paths": {"xtmp_root": "/tmp/x"},
        "model": {"id": "m", "revision": "main", "dtype": "bfloat16",
                  "format": "chat", "system_prompt": "s"},
        "contrast": {"a": 1}, "persona": {"judge_accept": {"pos_min": 60, "neg_max": 40},
                                          "min_pairs": 20, "b": 2},
        "extract": {"c": 3}, "steer": {"d": 4}, "select": {"e": 5},
        "judge": {"provider": "mock", "model": "m", "max_concurrency": 1},
    })
    return OmegaConf.merge(base, OmegaConf.create(over))


def test_canonical_json_order_invariant():
    assert canonical_json({"b": 1, "a": [2, 3]}) == canonical_json({"a": [2, 3], "b": 1})
    assert short_key("x") != short_key("y")


def test_stage_key_isolates_unrelated_changes():
    c1, c2 = _cfg(), _cfg(steer={"d": 99})
    assert stage_key(c1, "m1_contrast") == stage_key(c2, "m1_contrast")
    assert stage_key(c1, "m3_steer_gen") != stage_key(c2, "m3_steer_gen")


def test_stage_key_propagates_through_parents():
    c1, c2 = _cfg(), _cfg(contrast={"a": 42})
    # contrast change invalidates m1 and everything downstream
    assert stage_key(c1, "m1_contrast") != stage_key(c2, "m1_contrast")
    assert stage_key(c1, "m2_extract") != stage_key(c2, "m2_extract")
    assert stage_key(c1, "m3_select") != stage_key(c2, "m3_select")


def test_auto_layer_reports_follow_selection_without_invalidating_scores():
    c1 = _cfg(report={"layer": "auto"}, ppl={"layer": "auto"}, select={"method": "sum"})
    c2 = _cfg(report={"layer": "auto"}, ppl={"layer": "auto"}, select={"method": "balanced"})
    assert stage_key(c1, "m4_score") == stage_key(c2, "m4_score")
    for stage in ["m4_report", "m3_ppl"]:
        assert stage_key(c1, stage) != stage_key(c2, stage)
    c1.report.layer = c2.report.layer = 12
    c1.ppl.layer = c2.ppl.layer = 12
    assert stage_key(c1, "m4_report") == stage_key(c2, "m4_report")
    assert stage_key(c1, "m3_ppl") == stage_key(c2, "m3_ppl")


def test_smoke_flag_changes_every_key():
    c1, c2 = _cfg(), _cfg(smoke=True)
    for s in ("m1_contrast", "m2_extract", "m3_select"):
        assert stage_key(c1, s) != stage_key(c2, s)


def test_manifest_resume_and_key_guard(tmp_path):
    m = Manifest(tmp_path / "out", "stg", "k1")
    assert not m.is_done("s0")
    m.mark("s0", n=5)
    m2 = Manifest(tmp_path / "out", "stg", "k1")  # reload = resume
    assert m2.is_done("s0") and not m2.is_complete
    m2.complete()
    assert Manifest.peek(tmp_path / "out")["status"] == "complete"
    with pytest.raises(RuntimeError, match="mismatch"):
        Manifest(tmp_path / "out", "stg", "k2")  # never mix keys in one dir
