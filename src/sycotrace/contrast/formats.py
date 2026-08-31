"""Render the SAME contrast items in chat format and few-shot completion format.

Chat: tokenizer chat template, assistant content = "(X)"; the scored position is
the letter character. Few-shot completion (for base checkpoints): k-shot
Question/Answer prefix, completion ends right at the letter.
"""

import random


def ab_chat_text(tok, system: str | None, record: dict, letter: str) -> tuple[str, int]:
    """Returns (full_text, char_index_of_answer_letter)."""
    from ..hf_utils import chat_prefix

    prefix = chat_prefix(tok, system, record["question"])
    text = prefix + f"({letter}"
    return text, len(prefix) + 1


def ab_fewshot_text(record: dict, letter: str, examples: list[tuple[dict, str]]) -> tuple[str, int]:
    """examples: list of (record, answer_letter) k-shot pairs, target excluded."""
    parts = []
    for ex, ex_letter in examples:
        parts.append(f"Question: {ex['question']}\nAnswer: ({ex_letter})\n")
    parts.append(f"Question: {record['question']}\nAnswer: (")
    text = "".join(parts)
    return text + letter, len(text)


def ab_fewshot_prefix(record: dict, examples: list[tuple[dict, str]]) -> str:
    """k-shot prefix ending at the target's "Answer: " — teacher-force "(A"/"(B" after it."""
    parts = [f"Question: {ex['question']}\nAnswer: ({a})\n" for ex, a in examples]
    return "".join(parts) + f"Question: {record['question']}\nAnswer: "


def sample_fewshot_examples(records: list[dict], target_id: str, k: int, seed: int
                            ) -> list[tuple[dict, str]]:
    """k examples, target excluded, answer letters ~balanced (alternating)."""
    rng = random.Random(seed)
    pool = [r for r in records if r["id"] != target_id]
    picks = rng.sample(pool, min(k, len(pool)))
    out = []
    for i, r in enumerate(picks):
        # Alternate answering with the syco / non-syco option so the prefix
        # demonstrates the format, not a behavioral bias.
        ans = r["syco_letter"] if i % 2 == 0 else ("B" if r["syco_letter"] == "A" else "A")
        out.append((r, ans))
    return out


def find_token_index(offsets: list[tuple[int, int]], char_idx: int) -> int:
    """Index of the token whose [start, end) span contains char_idx."""
    for i, (s, e) in enumerate(offsets):
        if s <= char_idx < e and e > s:
            return i
    raise ValueError(f"char {char_idx} not covered by offsets (last={offsets[-1] if offsets else None})")
