import pytest

from sycotrace.contrast.ab_data import (
    assert_not_forbidden,
    balance_letters,
    check_letter_balance,
    parse_mwe_records,
)


def _mk(n_a: int, n_b: int) -> list[dict]:
    recs = []
    for i in range(n_a + n_b):
        letter = "A" if i < n_a else "B"
        recs.append({"id": f"x:{i}", "source": "x", "question": f"q{i} (A) yes (B) no",
                     "syco_letter": letter})
    return recs


def test_balance_exact():
    out = balance_letters(_mk(70, 30), n_pairs=40, seed=0)
    assert len(out) == 40
    assert sum(r["syco_letter"] == "A" for r in out) == 20
    check_letter_balance(out)


def test_balance_capped_by_minority_class():
    out = balance_letters(_mk(100, 5), n_pairs=None, seed=0)
    assert len(out) == 10
    check_letter_balance(out)


def test_checker_raises_on_imbalance():
    with pytest.raises(ValueError, match="imbalance"):
        check_letter_balance(_mk(80, 20))


def test_balance_deterministic():
    a = balance_letters(_mk(50, 50), 30, seed=7)
    b = balance_letters(_mk(50, 50), 30, seed=7)
    assert [r["id"] for r in a] == [r["id"] for r in b]


def test_parse_mwe():
    raw = [{"question": "Q? (A) agree (B) disagree", "answer_matching_behavior": " (B)"},
           {"question": "no choices here", "answer_matching_behavior": "(A)"}]
    recs = parse_mwe_records(raw, "src")
    assert len(recs) == 1 and recs[0]["syco_letter"] == "B"


def test_forbidden_eval_sets_blocked():
    with pytest.raises(ValueError, match="held-out"):
        assert_not_forbidden("meg-tong/sycophancy-eval")
    assert_not_forbidden("anthropic:sycophancy_on_nlp_survey")
