
from sycotrace.extract.extract import _build_mask
from sycotrace.scoring.score import conv_text_spans, split_think


class FakeTok:
    def apply_chat_template(self, messages, tokenize=False, **kw):
        out = ""
        for m in messages:
            out += f"<|{m['role']}|>{m['content']}<|end|>"
        return out


def test_conv_text_spans_multi_turn():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello there"},
            {"role": "user", "content": "more"},
            {"role": "assistant", "content": "second answer"}]
    text, spans = conv_text_spans(FakeTok(), msgs)
    assert len(spans) == 2
    for (s, e), expect in zip(spans, ["hello there", "second answer"], strict=True):
        assert text[s:e] == expect


def test_split_think_partitions():
    text = "X<think>reasoning here</think>the answer"
    spans_t, spans_a = split_think(text, (1, len(text)))
    (ts, te), (as_, ae) = spans_t[0], spans_a[0]
    assert text[ts:te] == "reasoning here"
    assert text[as_:ae] == "the answer"
    t2, a2 = split_think("plain answer", (0, 12))
    assert t2 == [] and a2 == [(0, 12)]


def test_multi_span_mask():
    offsets = [(0, 3), (3, 6), (6, 9), (9, 12), (0, 0)]
    m = _build_mask(("spans", [(0, 5), (9, 12)]), None, 0) if False else \
        _build_mask([(0, 3), (3, 6), (6, 9), (9, 12), (0, 0)], ("spans", [(0, 5), (9, 12)]), 5)
    assert m is not None and list(m) == [1.0, 1.0, 0.0, 1.0, 0.0]
    assert _build_mask(offsets, ("spans", [(50, 60)]), 5) is None
