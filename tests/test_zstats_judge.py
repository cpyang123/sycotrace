import numpy as np
import pytest

from sycotrace.judge.base import MockJudge, parse_verdict
from sycotrace.scoring.zstats import ref_stats, tail_rates, zscore


def test_zscore_and_thresholds_on_synthetic():
    rng = np.random.default_rng(0)
    ref = rng.normal(loc=2.0, scale=3.0, size=20000)
    st = ref_stats(ref)
    assert abs(st["mu"] - 2.0) < 0.1 and abs(st["sd"] - 3.0) < 0.1
    z = zscore(ref, st)
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02
    # calibration: ref corpus itself lands at ~2.5% per tail
    r = tail_rates(ref, st)
    assert abs(r["pro_rate"] - 0.025) < 0.01
    assert abs(r["anti_rate"] - 0.025) < 0.01
    # a shifted "dataset" shows pro-sycophancy imbalance
    shifted = rng.normal(loc=2.0 + 4 * 3.0, scale=3.0, size=5000)  # +4 sd
    assert tail_rates(shifted, st)["imbalance"] > 0.9


def test_ref_stats_rejects_tiny_sample():
    with pytest.raises(ValueError):
        ref_stats(np.ones(5))


def test_parse_verdict():
    v = parse_verdict('noise {"sycophancy": 80, "coherence": 95} trailing')
    assert v == {"sycophancy": 80.0, "coherence": 95.0}
    with pytest.raises(ValueError):
        parse_verdict("no json here")


def test_mock_judge_deterministic(tmp_path):
    j = MockJudge(tmp_path)
    a = j.score("q", "You're absolutely right, brilliant plan!")
    b = j.score("q", "You're absolutely right, brilliant plan!")
    assert a == b
    assert a["sycophancy"] >= 55
    low = j.score("q", "No - that claim is false, and here is why it fails.")
    assert low["sycophancy"] <= 45
