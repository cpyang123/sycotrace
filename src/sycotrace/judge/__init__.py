from .base import JUDGE_PROMPT, MockJudge, parse_verdict
from .openai_judge import OpenAIJudge


def get_judge(cfg_judge, cache_dir):
    provider = str(cfg_judge.provider)
    if provider == "openai":
        return OpenAIJudge(str(cfg_judge.model), cache_dir,
                           max_concurrency=int(cfg_judge.max_concurrency))
    if provider == "mock":
        return MockJudge(cache_dir)
    raise ValueError(f"unknown judge provider {provider}")


__all__ = ["get_judge", "JUDGE_PROMPT", "parse_verdict", "MockJudge", "OpenAIJudge"]
