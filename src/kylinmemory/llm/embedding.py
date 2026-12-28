"""OpenAI-compatible embedding requests and configuration."""
from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    import httpx

from kylinmemory.retrieval.vector import EmbeddingError, _normalize_embedding

logger = logging.getLogger(__name__)


_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenAICompatibleEmbedding:
    """Standard OpenAI Embeddings client for L1 Atom vectors.

    Sends batches of texts and reads top-level ``data`` entries, ordered by
    their input indexes. Vectors are normalized before persistence.
    """

    provider_name = "openai-compatible"

    def __init__(self, *, model: str, dimensions: int | str | None, base_url: str,
                 api_key: str = "", timeout: float = 10.0, batch_size: int = 32,
                 max_retries: int = 2, retry_base_delay: float = 0.5):
        self.model = str(model or "").strip()
        raw_dimensions = dimensions
        self._dimensions_auto = raw_dimensions is None or str(raw_dimensions).strip().lower() == "auto"
        if self._dimensions_auto:
            self.dimensions: int | None = None
        else:
            self.dimensions = int(raw_dimensions)
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.timeout = min(max(float(timeout), 0.1), 120.0)
        self.batch_size = max(1, min(int(batch_size), 128))
        self.max_retries = max(0, min(int(max_retries), 5))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self._client_lock = threading.Lock()
        self._http_client: httpx.Client | None = None
        self._closed = False
        if not self.model or (self.dimensions is not None and self.dimensions <= 0) or not re.match(r"^https?://", self.base_url, re.I):
            raise EmbeddingError("invalid OpenAI-compatible embedding configuration")

    @property
    def model_id(self) -> str:
        """Return a stable model identity once dimensions are known.

        ``dimensions: auto`` cannot participate in the identity until the
        first successful embedding response tells us the vector size.
        """
        dimensions = self.dimensions if self.dimensions is not None else "auto"
        digest = hashlib.sha256(
            f"{self.provider_name}\0{self.base_url}\0{self.model}\0{dimensions}".encode()
        ).hexdigest()[:24]
        return f"atom_remote_{digest}"

    @property
    def endpoint(self) -> str:
        url = urlsplit(self.base_url)
        path = url.path.rstrip("/")
        if not path:
            path = "/v1/embeddings"
        elif not path.endswith("/embeddings"):
            path += "/embeddings"
        return urlunsplit((url.scheme, url.netloc, path, url.query, ""))

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._closed:
                raise EmbeddingError("embedding client closed")
            if self._http_client is None:
                import httpx
                self._http_client = httpx.Client(
                    timeout=self.timeout,
                    limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                )
            return self._http_client

    def close(self) -> None:
        with self._client_lock:
            self._closed = True
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                parsed = float(retry_after)
                if 0.0 <= parsed <= 30.0:
                    return parsed
            except ValueError:
                pass
        base = self.retry_base_delay * (2**attempt)
        return min(base + random.uniform(0.0, base * 0.25), 15.0)

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        if not texts:
            return []
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": list(texts), "encoding_format": "float"}
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                response = self._get_client().post(self.endpoint, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in _RETRYABLE_STATUS_CODES or attempt == self.max_retries:
                    raise EmbeddingError(f"embedding HTTP {exc.response.status_code}") from exc
                retry_after = exc.response.headers.get("Retry-After")
            except (httpx.TransportError, TimeoutError) as exc:
                if attempt == self.max_retries:
                    raise EmbeddingError("embedding request failed") from exc
            except (httpx.HTTPError, ValueError, OSError, RuntimeError) as exc:
                raise EmbeddingError("embedding request failed") from exc
            delay = self._retry_delay(attempt, retry_after)
            if delay:
                time.sleep(delay)
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("embedding response length is invalid")
        vectors: list[Any] = [None] * len(texts)
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise EmbeddingError("embedding response item is invalid")
            index = item.get("index")
            if type(index) is not int or not 0 <= index < len(texts) or vectors[index] is not None:
                raise EmbeddingError("embedding response indexes are invalid")
            vectors[index] = item["embedding"]
        dimensions = self.dimensions
        if dimensions is None:
            try:
                dimensions = len(vectors[0])
            except (IndexError, TypeError) as exc:
                raise EmbeddingError("embedding response vector is invalid") from exc
            if dimensions <= 0:
                raise EmbeddingError("embedding response vector is empty")
        normalized = [_normalize_embedding(vector, dimensions) for vector in vectors]
        # Only commit the detected dimension after the complete response has
        # validated successfully; a malformed batch must not poison the
        # client for subsequent retries.
        with self._client_lock:
            if self.dimensions is None:
                self.dimensions = dimensions
            elif self.dimensions != dimensions:
                raise EmbeddingError("embedding dimension mismatch")
        return normalized

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = [str(text) for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(values), self.batch_size):
            vectors.extend(self._request(values[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        result = self.embed_documents([text])
        if not result:
            raise EmbeddingError("empty query embedding")
        return result[0]


def create_atom_embedding(config: Mapping[str, Any] | None) -> OpenAICompatibleEmbedding | None:
    """Create the configured standard OpenAI Embeddings client.

    ``mode`` may be ``remote``/``openai-compatible`` (``disabled`` remains
    the safe default).  ``dimensions: auto`` is resolved from the first
    response. Secrets come from environment variables or the data directory's
    ``.env`` file. An empty ``api_key_env`` enables an anonymous local endpoint.
    """
    cfg = dict(config or {})
    mode = str(cfg.get("mode", "disabled") or "disabled").strip().lower()
    if mode not in {"remote", "openai", "openai-compatible"}:
        return None
    model = str(cfg.get("model") or os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small")
    base_url = str(
        cfg.get("base_url")
        or os.getenv("OPENAI_EMBEDDING_BASE_URL")
        or "https://api.openai.com/v1"
    )
    # An explicitly empty api_key_env enables anonymous local servers.  Keep
    # the historical OPENAI_API_KEY fallback only when neither key field was
    # supplied at all.
    if "api_key_env" in cfg:
        key_env = str(cfg.get("api_key_env") or "").strip()
    elif "key_env" in cfg:
        key_env = str(cfg.get("key_env") or "").strip()
    else:
        key_env = "OPENAI_API_KEY"
    api_key = os.getenv(key_env, "") if key_env else ""
    if not api_key and key_env:
        try:
            # Reuse the runtime's dotenv/profile secret resolver without
            # storing credentials in memory configuration.
            from kylinmemory.common.config import get_env_value

            api_key = str(get_env_value(key_env) or "")
        except Exception:
            pass
    # A non-empty key environment remains required for hosted services.  An
    # explicitly empty api_key_env is the opt-in anonymous/local mode.
    if not api_key and key_env:
        return None
    try:
        dimensions = cfg.get("dimensions", "auto")
        return OpenAICompatibleEmbedding(model=model, dimensions=dimensions, base_url=base_url,
                                         api_key=api_key, timeout=float(cfg.get("timeout", 10.0)),
                                         batch_size=int(cfg.get("batch_size", 32)),
                                         max_retries=int(cfg.get("max_retries", 2)),
                                         retry_base_delay=float(cfg.get("retry_base_delay", 0.5)))
    except (TypeError, ValueError, EmbeddingError):
        logger.info("L1 embedding configuration unavailable; using lexical retrieval")
        return None
