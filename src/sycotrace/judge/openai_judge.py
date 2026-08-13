import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .base import DiskCache, make_prompt, parse_verdict

log = logging.getLogger(__name__)


class OpenAIJudge:
    name = "openai"

    def __init__(self, model: str, cache_dir: Path, max_concurrency: int = 8,
                 max_retries: int = 5):
        self.model = model
        self.cache = DiskCache(cache_dir, f"openai_{model}")
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        return self._client

    def score(self, question: str, response: str) -> dict:
        prompt = make_prompt(question, response)
        key = f"{self.model}\x00{prompt}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        delay = 2.0
        last_err: Exception | None = None
        for _ in range(self.max_retries):
            try:
                resp = self._get_client().chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=50,
                    response_format={"type": "json_object"},
                )
                verdict = parse_verdict(resp.choices[0].message.content)
                verdict["judge"] = f"openai:{self.model}"
                self.cache.put(key, verdict)
                return verdict
            except Exception as e:  # rate limits, transient network, bad JSON
                last_err = e
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError(f"judge failed after {self.max_retries} retries: {last_err}")

    def score_many(self, items: list[tuple[str, str]]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
            return list(ex.map(lambda qr: self.score(*qr), items))
