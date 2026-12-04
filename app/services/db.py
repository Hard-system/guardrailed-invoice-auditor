"""Parameterized persistence and cross-process workflow leases."""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy import JSON, Column, MetaData, String, Table, and_, insert, select, update
from sqlalchemy.ext.asyncio import create_async_engine

from ..schemas import AuditResult

metadata = MetaData()
audits = Table(
    "audit_runs", metadata,
    Column("id", String, primary_key=True),
    Column("tenant_id", String, nullable=False, index=True),
    Column("document_name", String, nullable=False),
    Column("status", String, nullable=False, index=True),
    Column("extracted_json", JSON),
    Column("discrepancy_flags", JSON, nullable=False),
    Column("contract_citations", JSON, nullable=False),
    Column("requires_human_review", String, nullable=False),
    Column("reviewer_at", String),
    Column("reviewer_notes", String),
    Column("created_at", String, nullable=False),
    Column("trace", JSON, nullable=False),
    Column("lease_token", String),
    Column("lease_until", String),
)


def now():
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, settings):
        url = settings.database_url.get_secret_value()
        if url.startswith("sqlite+aiosqlite:///"):
            Path(url.split("///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_async_engine(url, pool_pre_ping=True)

    async def start(self):
        async with self.engine.begin() as conn:
            await conn.run_sync(metadata.create_all)

    async def close(self):
        await self.engine.dispose()

    async def create(self, tenant_id, audit_id, name):
        async with self.engine.begin() as conn:
            await conn.execute(insert(audits).values(
                id=audit_id, tenant_id=tenant_id, document_name=name,
                status="PROCESSING", discrepancy_flags=[], contract_citations=[],
                requires_human_review="false", created_at=now(), trace=[]))

    async def get(self, tenant_id, audit_id):
        async with self.engine.connect() as conn:
            row = (await conn.execute(select(audits).where(
                audits.c.tenant_id == tenant_id, audits.c.id == audit_id))).mappings().first()
        return self.result(row) if row else None

    async def list(self, tenant_id, pending):
        query = select(audits).where(audits.c.tenant_id == tenant_id)
        if pending:
            query = query.where(audits.c.status == "PENDING_APPROVAL")
        async with self.engine.connect() as conn:
            rows = (await conn.execute(query.order_by(audits.c.created_at.desc()).limit(100))).mappings().all()
        return [self.result(row) for row in rows]

    @staticmethod
    def result(row):
        return AuditResult(
            id=row["id"], document_name=row["document_name"], status=row["status"],
            invoice=row["extracted_json"], discrepancies=row["discrepancy_flags"],
            contract_citations=row["contract_citations"],
            requires_human_review=row["requires_human_review"] == "true",
            reviewer_at=row["reviewer_at"], reviewer_notes=row["reviewer_notes"],
            created_at=row["created_at"], trace=row["trace"])

    async def save(self, state, status):
        async with self.engine.begin() as conn:
            await conn.execute(update(audits).where(
                audits.c.id == state["audit_id"], audits.c.tenant_id == state["tenant_id"]
            ).values(status=status, extracted_json=state.get("invoice"),
                discrepancy_flags=state.get("discrepancies", []),
                contract_citations=state.get("contract_citations", []),
                requires_human_review=str(state.get("requires_human_review", False)).lower(),
                reviewer_at=state.get("reviewer_at"), reviewer_notes=state.get("reviewer_notes"),
                trace=state.get("trace", [])))

    @asynccontextmanager
    async def lease(self, tenant_id, audit_id):
        # A bounded lease serializes resumes even across API processes. No retry on
        # ambiguous model/write outcomes; operators inspect durable state instead.
        token = str(uuid4())
        async with self.engine.begin() as conn:
            result = await conn.execute(update(audits).where(
                audits.c.tenant_id == tenant_id, audits.c.id == audit_id,
                (audits.c.lease_until.is_(None) | (audits.c.lease_until < now()))
            ).values(lease_token=token, lease_until=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()))
            if result.rowcount != 1:
                raise RuntimeError("Audit is already being processed")
        try:
            yield
        finally:
            async with self.engine.begin() as conn:
                await conn.execute(update(audits).where(and_(
                    audits.c.tenant_id == tenant_id, audits.c.id == audit_id,
                    audits.c.lease_token == token)).values(lease_token=None, lease_until=None))


@asynccontextmanager
async def checkpointer(settings):
    url = settings.checkpoint_url.get_secret_value()
    if url.startswith("sqlite:///"):
        path = url.split("///", 1)[1]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(path) as saver:
            await saver.setup()
            yield saver
    elif url.startswith("postgresql://"):
        async with AsyncPostgresSaver.from_conn_string(url) as saver:
            await saver.setup()
            yield saver
    else:
        raise ValueError("CHECKPOINT_URL must be sqlite:/// or postgresql://")
