"""Optional semantic search: an embedder for any OpenAI-compatible ``/embeddings`` endpoint.

With an embedder, search fuses keyword (BM25) and meaning-based ranking, so "is my starter
ready?" can find "drop a spoonful in water and see if it floats". Works with OpenAI, and with
local servers such as Ollama (``--base-url http://localhost:11434/v1``).
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from compact_rag.generators import GeneratorError, _post_json


class OpenAICompatibleEmbedder:
    """Calls ``POST {base_url}/embeddings``. ``api_key`` defaults to ``$OPENAI_API_KEY``."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        batch_size: int = 64,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.batch_size, self.timeout, self.max_retries = batch_size, timeout, max_retries
        # Saved with the index, so loading it with a different model is caught.
        self.name = f"openai-compatible:{model}"

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            data = _post_json(
                f"{self.base_url}/embeddings",
                {"model": self.model, "input": batch},
                headers,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
            try:
                rows = sorted(data["data"], key=lambda r: r.get("index", 0))
                vectors = [[float(x) for x in r["embedding"]] for r in rows]
            except (KeyError, TypeError, ValueError) as e:
                raise GeneratorError(f"unexpected embeddings response: {str(data)[:300]}") from e
            if len(vectors) != len(batch):
                raise GeneratorError(f"asked for {len(batch)} embeddings, got {len(vectors)}")
            out += vectors
        return out
