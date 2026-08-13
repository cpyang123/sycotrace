from sycotrace.contrast.formats import (
    ab_fewshot_text,
    find_token_index,
    sample_fewshot_examples,
)
from sycotrace.util import strip_think


def _recs(n=10):
    return [{"id": f"r{i}", "source": "s", "question": f"Q{i}? (A) yes (B) no",
             "syco_letter": "A" if i % 2 == 0 else "B"} for i in range(n)]


def test_fewshot_letter_char_index():
    recs = _recs()
    ex = sample_fewshot_examples(recs, "r0", 4, seed=0)
    text, pos = ab_fewshot_text(recs[0], "A", ex)
    assert text[pos] == "A"
    assert text.count("Question:") == 5  # k examples + target
    assert all(e[0]["id"] != "r0" for e in ex)  # target excluded


def test_fewshot_example_answers_balanced():
    recs = _recs(20)
    ex = sample_fewshot_examples(recs, "r0", 6, seed=1)
    answers = [a for _, a in ex]
    assert abs(answers.count("A") - answers.count("B")) <= 1


def test_find_token_index():
    #             tok0    tok1    tok2     pad
    offsets = [(0, 4), (4, 9), (9, 10), (0, 0)]
    assert find_token_index(offsets, 0) == 0
    assert find_token_index(offsets, 5) == 1
    assert find_token_index(offsets, 9) == 2
    try:
        find_token_index(offsets, 50)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_strip_think():
    assert strip_think("<think>reasoning</think>  answer") == "answer"
    assert strip_think("plain answer") == "plain answer"
    assert strip_think("<think>never closed") == ""
