"""Docling structure-aware contract indexing with mandatory tenant isolation."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from ..config import Settings
from .llm import ProviderEmbedding, _endpoint, _headers

COLLECTION_NAME = "contracts"
DENSE_VECTOR_NAME = "text-dense"
MAX_CHUNK_CHARS = 6_000
RETRIEVAL_TOP_K = 5


def tenant_filters(tenant_id: str) -> MetadataFilters:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("A nonempty tenant ID is required")
    return MetadataFilters(
        filters=[
            MetadataFilter(key="tenant_id", value=tenant_id, operator=FilterOperator.EQ)
        ],
        condition=FilterCondition.AND,
    )


class Rag:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: QdrantClient | None = None
        self._store: QdrantVectorStore | None = None
        self._embedding: ProviderEmbedding | None = None
        self._closed = False
        self._semaphore = asyncio.Semaphore(1)
        self._lock = threading.Lock()

    tenant_filters = staticmethod(tenant_filters)

    async def _run(self, function: Callable, *args: Any) -> Any:
        async with self._semaphore:

            def locked() -> Any:
                with self._lock:
                    return function(*args)

            task = asyncio.create_task(asyncio.to_thread(locked))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError as cancelled:
                try:
                    await asyncio.shield(task)
                finally:
                    raise cancelled

    async def start(self) -> None:
        await self._run(self._start)

    async def health(self) -> None:
        def probe() -> None:
            if self._closed or self._client is None:
                raise RuntimeError("RAG is not started")
            self._client.get_collections()

        await self._run(probe)

    def _start(self) -> None:
        if self._closed:
            raise RuntimeError("RAG is closed")
        if self._store is not None:
            return
        if self.settings.embedding_dimensions < 1:
            raise ValueError("Embedding dimensions must be positive")
        if self._client is None:
            key = _headers(self.settings.qdrant_api_key).get("Authorization", "")
            self._client = QdrantClient(
                url=_endpoint(self.settings.qdrant_url, ""),
                api_key=key.removeprefix("Bearer ") or None,
                timeout=30,
                prefer_grpc=False,
                trust_env=False,
                follow_redirects=False,
            )
        client = self._client
        if not client.collection_exists(COLLECTION_NAME):
            try:
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config={
                        DENSE_VECTOR_NAME: models.VectorParams(
                            size=self.settings.embedding_dimensions,
                            distance=models.Distance.COSINE,
                        )
                    },
                )
            except UnexpectedResponse as error:
                # Only a concurrent creator's conflict is recoverable.
                if error.status_code not in {400, 409} or not client.collection_exists(
                    COLLECTION_NAME
                ):
                    raise
        info = client.get_collection(COLLECTION_NAME)
        vectors = info.config.params.vectors
        vector = (
            vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, dict) else vectors
        )
        if (
            vector is None
            or vector.size != self.settings.embedding_dimensions
            or vector.distance != models.Distance.COSINE
        ):
            raise ValueError(
                "Contracts collection vector configuration mismatch; reindex explicitly"
            )
        for field in ("tenant_id", "document_id"):
            if field not in info.payload_schema:
                client.create_payload_index(
                    collection_name=COLLECTION_NAME,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            elif (
                info.payload_schema[field].data_type != models.PayloadSchemaType.KEYWORD
            ):
                raise ValueError(f"Contracts payload index {field} must be keyword")
        store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            dense_vector_name=DENSE_VECTOR_NAME,
            enable_hybrid=False,
            index_doc_id=False,
            batch_size=16,
            parallel=1,
        )
        if self._embedding is None:
            self._embedding = ProviderEmbedding(self.settings)
        self._store = store

    async def index_contract(
        self, tenant_id: str, document_name: str, parsed: dict, document_id: str
    ) -> int:
        tenant_filters(tenant_id)
        if (
            not isinstance(document_id, str)
            or not document_id.strip()
            or not isinstance(document_name, str)
            or not document_name.strip()
        ):
            raise ValueError("Document ID and name are required")
        return await self._run(
            self._index_contract, tenant_id, document_name, parsed, document_id
        )

    def _index_contract(
        self, tenant_id: str, document_name: str, parsed: dict, document_id: str
    ) -> int:
        if self._closed or self._store is None or self._embedding is None:
            raise RuntimeError("Call await rag.start() before indexing")
        from docling_core.transforms.chunker.hierarchical_chunker import (
            HierarchicalChunker,
        )
        from docling_core.types.doc import DocItemLabel, DoclingDocument

        document = DoclingDocument.model_validate(parsed["document"])
        chunker = HierarchicalChunker()
        nodes = []
        for chunk in chunker.chunk(dl_doc=document):
            if not chunk.text.strip():
                continue
            text = chunker.contextualize(chunk)
            is_table = any(
                item.label == DocItemLabel.TABLE for item in chunk.meta.doc_items
            )
            if is_table and len(text) > MAX_CHUNK_CHARS:
                raise ValueError(
                    "Contract table exceeds chunk limit; tables are never split"
                )
            # Repeat the heading/caption context on every long-paragraph piece.
            prefix = chunker.contextualize(chunk.model_copy(update={"text": ""}))
            available = MAX_CHUNK_CHARS - len(prefix)
            if available < 1:
                raise ValueError("Contract chunk context exceeds chunk limit")
            pieces = [text] if len(text) <= MAX_CHUNK_CHARS else []
            if not pieces:
                remaining = chunk.text
                while remaining:
                    end = min(available, len(remaining))
                    if end < len(remaining):
                        boundary = max(
                            remaining.rfind("\n", 0, end), remaining.rfind(" ", 0, end)
                        )
                        if boundary > 0:
                            end = boundary + 1
                    pieces.append(prefix + remaining[:end])
                    remaining = remaining[end:]
            for piece in pieces:
                node_id = str(uuid4())
                metadata = {
                    "tenant_id": tenant_id,
                    "document_id": document_id,
                    "document_name": document_name,
                    "citation_id": node_id,
                }
                nodes.append(
                    TextNode(
                        id_=node_id,
                        text=piece,
                        metadata=metadata,
                        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=document_id)},
                        excluded_embed_metadata_keys=list(metadata),
                        excluded_llm_metadata_keys=list(metadata),
                    )
                )
        if not nodes:
            raise ValueError("Contract contains no indexable content")
        try:
            VectorStoreIndex(
                nodes,
                embed_model=self._embedding,
                storage_context=StorageContext.from_defaults(vector_store=self._store),
                show_progress=False,
            )
        except Exception:
            # A batch may have committed before the provider/store failed.
            self._client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(filter=models.Filter(must=[
                    models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                ])),
                wait=True,
            )
            raise
        return len(nodes)

    async def retrieve(self, tenant_id: str, query: str) -> list[dict]:
        filters = tenant_filters(tenant_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A nonempty retrieval query is required")
        return await self._run(self._retrieve, tenant_id, query, filters)

    def _retrieve(
        self, tenant_id: str, query: str, filters: MetadataFilters
    ) -> list[dict]:
        if self._closed or self._store is None or self._embedding is None:
            raise RuntimeError("Call await rag.start() before retrieval")
        retriever = VectorStoreIndex.from_vector_store(
            self._store, embed_model=self._embedding
        ).as_retriever(filters=filters, similarity_top_k=RETRIEVAL_TOP_K)
        result = []
        for hit in retriever.retrieve(query):
            metadata = hit.node.metadata
            # Do not use Python assert: it disappears with python -O.
            if metadata.get("tenant_id") != tenant_id:
                raise RuntimeError("Tenant isolation violation in retrieved contract")
            result.append(
                {
                    "citation_id": metadata["citation_id"],
                    "document_id": metadata["document_id"],
                    "document_name": metadata["document_name"],
                    "text": hit.node.text,
                    "score": hit.score,
                }
            )
        return result

    async def close(self) -> None:
        # Serialize closure with in-flight operations, just like startup.
        try:
            await self._run(self._close)
        finally:
            if self._embedding is not None:
                await self._embedding.close()

    def _close(self) -> None:
        self._closed = True
        self._store = None
        if self._client is not None:
            self._client.close()
            self._client = None
