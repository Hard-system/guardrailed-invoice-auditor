"""Bounded REST integrations for structured generation and embeddings."""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, TypeVar

import httpx
from llama_index.core.embeddings import BaseEmbedding
from pydantic import BaseModel, PrivateAttr

from ..config import Settings

MAX_CONTENT_CHARS = 200_000
MAX_RESPONSE_BYTES = 2_000_000
MAX_EMBEDDING_RESPONSE_BYTES = 16_000_000
REQUEST_TIMEOUT = 120.0
EMBED_BATCH_SIZE = 16
Model = TypeVar("Model", bound=BaseModel)


def _endpoint(base: str, suffix: str) -> str:
    url = httpx.URL(str(base))
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "Provider URL must be an HTTP(S) base URL without credentials, query or fragment"
        )
    # OpenAI bases include /v1; Ollama bases normally have no path.
    return str(url).rstrip("/") + suffix


def _headers(key: Any) -> dict[str, str]:
    if hasattr(key, "get_secret_value"):
        key = key.get_secret_value()
    return {"Authorization": f"Bearer {key}"} if key else {}


async def _post_json(
    client: httpx.AsyncClient, url: str, payload: dict, limit: int
) -> Any:
    async with asyncio.timeout(REQUEST_TIMEOUT):
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            if response.is_redirect:
                raise ValueError("Provider redirects forbidden")
            data = bytearray()
            async for part in response.aiter_bytes():
                if len(data) + len(part) > limit:
                    raise ValueError("Provider response exceeds size limit")
                data.extend(part)
    return json.loads(data)


class ProviderEmbedding(BaseEmbedding):
    _settings: Settings = PrivateAttr()
    _client: httpx.Client = PrivateAttr()
    _async_client: httpx.AsyncClient = PrivateAttr()
    _provider: str = PrivateAttr()
    _url: str = PrivateAttr()

    def __init__(self, settings: Settings) -> None:
        provider = (
            getattr(settings, "embedding_provider", None) or settings.llm_provider
        )
        if provider not in {"ollama", "openai", "tei"}:
            raise ValueError("Unsupported embedding provider")
        if settings.embedding_dimensions < 1:
            raise ValueError("Embedding dimensions must be positive")
        url = _endpoint(
            settings.embedding_base_url,
            {"ollama": "/api/embed", "openai": "/embeddings", "tei": "/embed"}[
                provider
            ],
        )
        super().__init__(
            model_name=settings.embedding_model, embed_batch_size=EMBED_BATCH_SIZE
        )
        self._settings = settings
        self._provider = provider
        self._url = url
        kwargs = {
            "timeout": httpx.Timeout(REQUEST_TIMEOUT, connect=10.0),
            "follow_redirects": False,
            "trust_env": False,
            "headers": _headers(settings.embedding_api_key),
            "limits": httpx.Limits(max_connections=4, max_keepalive_connections=2),
        }
        self._client = httpx.Client(**kwargs)
        self._async_client = httpx.AsyncClient(**kwargs)

    def _payload(self, texts: list[str]) -> dict:
        if (
            not texts
            or len(texts) > EMBED_BATCH_SIZE
            or any(not isinstance(t, str) for t in texts)
        ):
            raise ValueError("Invalid embedding batch")
        if sum(map(len, texts)) > MAX_CONTENT_CHARS:
            raise ValueError("Embedding input exceeds character limit")
        if self._provider == "tei":
            return {"inputs": texts}
        payload = {"model": self.model_name, "input": texts}
        if self._provider == "ollama":
            payload["truncate"] = False
        else:
            payload["encoding_format"] = "float"
        return payload

    def _vectors(self, data: Any, count: int) -> list[list[float]]:
        if self._provider == "tei":
            vectors = data
        elif self._provider == "ollama":
            vectors = data["embeddings"]
        else:
            rows = data["data"]
            if not isinstance(rows, list) or sorted(
                row["index"] for row in rows
            ) != list(range(count)):
                raise ValueError("Invalid embedding response indices")
            vectors = [
                row["embedding"] for row in sorted(rows, key=lambda row: row["index"])
            ]
        if not isinstance(vectors, list) or len(vectors) != count:
            raise ValueError("Embedding response count mismatch")
        result = []
        for vector in vectors:
            if (
                not isinstance(vector, list)
                or len(vector) != self._settings.embedding_dimensions
            ):
                raise ValueError("Embedding dimensions mismatch")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (float, int))
                or not math.isfinite(v)
                for v in vector
            ):
                raise ValueError("Embedding contains invalid values")
            result.append([float(v) for v in vector])
        return result

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = []
        for offset in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[offset : offset + EMBED_BATCH_SIZE]
            deadline = time.monotonic() + REQUEST_TIMEOUT
            with self._client.stream(
                "POST", self._url, json=self._payload(batch)
            ) as response:
                response.raise_for_status()
                if response.is_redirect:
                    raise ValueError("Provider redirects forbidden")
                data = bytearray()
                for part in response.iter_bytes():
                    if time.monotonic() > deadline:
                        raise TimeoutError("Embedding request timed out")
                    if len(data) + len(part) > MAX_EMBEDDING_RESPONSE_BYTES:
                        raise ValueError("Embedding response exceeds size limit")
                    data.extend(part)
            vectors.extend(self._vectors(json.loads(data), len(batch)))
        return vectors

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return (await self._aget_text_embeddings([query]))[0]

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return (await self._aget_text_embeddings([text]))[0]

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for offset in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[offset : offset + EMBED_BATCH_SIZE]
            data = await _post_json(
                self._async_client,
                self._url,
                self._payload(batch),
                MAX_EMBEDDING_RESPONSE_BYTES,
            )
            vectors.extend(self._vectors(data, len(batch)))
        return vectors

    async def close(self) -> None:
        try:
            await self._async_client.aclose()
        finally:
            await asyncio.to_thread(self._client.close)


class ModelClient:
    def __init__(self, settings: Settings) -> None:
        if settings.llm_provider not in {"ollama", "openai"}:
            raise ValueError("Unsupported LLM provider")
        self.settings = settings
        self._url = _endpoint(
            settings.llm_base_url,
            "/api/chat" if settings.llm_provider == "ollama" else "/chat/completions",
        )
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10.0),
            follow_redirects=False,
            trust_env=False,
            headers=_headers(settings.llm_api_key),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )

    async def structured(self, schema: type[Model], system: str, content: str) -> Model:
        if len(content) > MAX_CONTENT_CHARS or len(system) > MAX_CONTENT_CHARS:
            raise ValueError("Model input exceeds character limit")
        json_schema = schema.model_json_schema()
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "stream": False,
        }
        if self.settings.llm_provider == "ollama":
            payload.update(
                format=json_schema, options={"temperature": 0, "num_predict": 8192}
            )
        else:
            # Strict structured output requires every object property to be
            # required. Defaults are not part of the provider's schema dialect.
            def strict(value: Any) -> None:
                if isinstance(value, dict):
                    value.pop("default", None)
                    if value.get("type") == "object" or "properties" in value:
                        if value.get("additionalProperties", False) is not False:
                            raise ValueError(
                                "OpenAI strict schemas cannot contain arbitrary-key objects"
                            )
                        value["additionalProperties"] = False
                        value["required"] = list(value.get("properties", {}))
                    for key in ("properties", "$defs"):
                        for child in value.get(key, {}).values():
                            strict(child)
                    for key in ("items", "not", "if", "then", "else"):
                        if key in value:
                            strict(value[key])
                    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
                        for child in value.get(key, []):
                            strict(child)

            strict(json_schema)
            payload.update(
                temperature=0,
                max_completion_tokens=8192,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_response",
                        "strict": True,
                        "schema": json_schema,
                    },
                },
            )
        data = await _post_json(self._client, self._url, payload, MAX_RESPONSE_BYTES)
        if self.settings.llm_provider == "ollama":
            if (
                data.get("done") is not True
                or data.get("done_reason", "stop") != "stop"
            ):
                raise ValueError("Incomplete model response")
            message = data["message"]
        else:
            choice = data["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("Incomplete model response")
            message = choice["message"]
        if (
            message.get("refusal")
            or message.get("tool_calls")
            or message.get("function_call")
        ):
            raise ValueError("Model refused or attempted a tool call")
        output = message.get("content")
        if not isinstance(output, str) or len(output) > MAX_CONTENT_CHARS:
            raise ValueError("Invalid model response content")
        return schema.model_validate_json(output)

    async def close(self) -> None:
        await self._client.aclose()
