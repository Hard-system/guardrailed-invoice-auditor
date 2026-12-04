import asyncio
import hashlib
import logging
import secrets
import zipfile
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from langgraph.types import Command
from sqlalchemy import text

from .config import Identity, Settings
from .graph.workflow import build_workflow
from .schemas import ApprovalRequest, AuditResult
from .services.db import Database, checkpointer, now
from .services.llm import ModelClient
from .services.parser import MAX_RELATIONSHIP_BYTES, Parser
from .services.rag import Rag

logger = logging.getLogger(__name__)
MAX_UPLOAD = 15 * 1024 * 1024
ALLOWED = {".pdf", ".docx", ".png", ".jpg"}


@asynccontextmanager
async def lifespan(app):
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        db = Database(settings)
        stack.push_async_callback(db.close)
        await db.start()
        saver = await stack.enter_async_context(checkpointer(settings))
        rag = Rag(settings)
        stack.push_async_callback(rag.close)
        await rag.start()
        model = ModelClient(settings)
        stack.push_async_callback(model.close)
        app.state.settings, app.state.db, app.state.rag = settings, db, rag
        app.state.parser = Parser(settings)
        app.state.graph = build_workflow(app.state.parser, rag, model, db, saver)
        app.state.capacity = asyncio.Semaphore(2)
        yield


app = FastAPI(title="Guardrailed Invoice & Contract Auditor", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    return response


def identity(x_api_key: str = Header(default="")) -> Identity:
    for token, actor in app.state.settings.auth_tokens.items():
        if secrets.compare_digest(x_api_key.encode(), token.encode()):
            return actor
    raise HTTPException(401, "Invalid API key")


def reviewer(actor=Depends(identity)):
    if actor.role != "reviewer":
        raise HTTPException(403, "Reviewer permission required")
    return actor


def config(tenant_id, audit_id):
    try:
        audit_id = str(UUID(audit_id))
    except ValueError:
        raise HTTPException(404, "Audit not found") from None
    return {"configurable": {"thread_id": f"{tenant_id}:{audit_id}"}}


def validate_content(path, extension):
    with path.open("rb") as source:
        signature = source.read(16)
    if extension == ".pdf" and not signature.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature")
    if extension == ".png" and not signature.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")
    if extension == ".jpg" and not signature.startswith(b"\xff\xd8\xff"):
        raise ValueError("Invalid JPEG signature")
    if extension == ".docx":
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > 2000 or sum(i.file_size for i in infos) > 60 * 1024 * 1024:
                raise ValueError("DOCX archive exceeds expansion limits")
            if "word/document.xml" not in archive.namelist():
                raise ValueError("Not a Word document")
            total = 0
            for item in infos:
                if item.filename.lower().endswith(".rels"):
                    total += item.file_size
                    if total > MAX_RELATIONSHIP_BYTES:
                        raise ValueError("DOCX relationships exceed size limit")
                    try:
                        root = ElementTree.fromstring(archive.read(item), forbid_dtd=True)
                    except (ElementTree.ParseError, DefusedXmlException) as error:
                        raise ValueError("Invalid DOCX relationship XML") from error
                    for relationship in root.iter():
                        if relationship.attrib.get("TargetMode", "").lower() == "external":
                            raise ValueError("External DOCX relationships forbidden")


async def upload(file):
    name = Path((file.filename or "document").replace("\\", "/")).name
    name = "".join(c for c in name if c.isascii() and (c.isalnum() or c in " ._-"))[:150]
    extension = Path(name).suffix.lower()
    if extension not in ALLOWED:
        raise HTTPException(415, "Allowed formats: PDF, DOCX, PNG, JPG")
    directory = app.state.settings.upload_dir / str(uuid4())
    directory.mkdir(mode=0o700)
    path = directory / ("document" + extension)
    try:
        size = 0
        with path.open("xb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "File exceeds 15 MB")
                output.write(chunk)
        if not size:
            raise HTTPException(400, "Empty file")
        await asyncio.to_thread(validate_content, path, extension)
        return path, name
    except HTTPException:
        path.unlink(missing_ok=True)
        directory.rmdir()
        raise
    except (ValueError, zipfile.BadZipFile):
        path.unlink(missing_ok=True)
        directory.rmdir()
        raise HTTPException(400, "Invalid document or forbidden external references") from None
    finally:
        await file.close()


async def execute(tenant_id, audit_id, value):
    cfg = config(tenant_id, audit_id)
    await app.state.graph.ainvoke(value, cfg)
    snapshot = await app.state.graph.aget_state(cfg)
    state = snapshot.values
    if snapshot.next:
        await app.state.db.save(state, "PENDING_APPROVAL")
    return await app.state.db.get(tenant_id, audit_id)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health/live")
async def live():
    return {"status": "live"}


@app.get("/health/ready")
async def ready():
    try:
        async with app.state.db.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        await asyncio.wait_for(app.state.rag.health(), 4)
    except Exception:
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return {"status": "ready", "model_providers_probed": False}


@app.get("/api/me")
async def me(actor=Depends(identity)):
    return actor


@app.post("/api/contracts")
async def contract(file: UploadFile = File(), actor=Depends(identity)):
    async with app.state.capacity:
        path, name = await upload(file)
        try:
            parsed = await app.state.parser.parse(path)
            chunks = await app.state.rag.index_contract(actor.tenant_id, name, parsed, str(uuid4()))
            return {"document_name": name, "chunks": chunks}
        except Exception:
            logger.warning("Contract indexing failed; document content omitted")
            raise HTTPException(502, "Contract indexing failed; check configured services") from None
        finally:
            path.unlink(missing_ok=True)
            path.parent.rmdir()


@app.post("/api/audits", response_model=AuditResult)
async def audit(file: UploadFile = File(), actor=Depends(identity)):
    async with app.state.capacity:
        path, name = await upload(file)
        audit_id = str(uuid4())
        initial = {"audit_id": audit_id, "tenant_id": actor.tenant_id,
                   "document_name": name, "upload_path": str(path), "trace": []}
        await app.state.db.create(actor.tenant_id, audit_id, name)
        try:
            async with app.state.db.lease(actor.tenant_id, audit_id):
                return await execute(actor.tenant_id, audit_id, initial)
        except Exception:
            snapshot = await app.state.graph.aget_state(config(actor.tenant_id, audit_id))
            await app.state.db.save(snapshot.values or initial, "FAILED")
            logger.warning("Audit %s failed; content and provider error omitted", audit_id)
            return await app.state.db.get(actor.tenant_id, audit_id)


@app.get("/api/audits", response_model=list[AuditResult])
async def audit_list(pending: bool = False, actor=Depends(reviewer)):
    return await app.state.db.list(actor.tenant_id, pending)


@app.get("/api/audits/{audit_id}", response_model=AuditResult)
async def audit_get(audit_id: str, actor=Depends(identity)):
    config(actor.tenant_id, audit_id)
    result = await app.state.db.get(actor.tenant_id, audit_id)
    if not result:
        raise HTTPException(404, "Audit not found")
    return result


@app.post("/api/audits/{audit_id}/approval", response_model=AuditResult)
async def approval(audit_id: str, request: ApprovalRequest, actor=Depends(reviewer), x_api_key: str = Header()):
    cfg = config(actor.tenant_id, audit_id)
    if not await app.state.db.get(actor.tenant_id, audit_id):
        raise HTTPException(404, "Audit not found")
    try:
        async with app.state.db.lease(actor.tenant_id, audit_id):
            snapshot = await app.state.graph.aget_state(cfg)
            result = await app.state.db.get(actor.tenant_id, audit_id)
            if result.status != "PENDING_APPROVAL" or not snapshot.next:
                raise HTTPException(409, "Audit is not awaiting approval")
            value = {**request.model_dump(), "reviewer_at": now(),
                     "reviewer_id": hashlib.sha256(x_api_key.encode()).hexdigest()[:16]}
            return await execute(actor.tenant_id, audit_id, Command(resume=value))
    except HTTPException:
        raise
    except RuntimeError:
        raise HTTPException(409, "Audit already being processed") from None
    except Exception:
        raise HTTPException(502, "Resume failed; inspect audit state before retrying") from None


@app.post("/api/audits/{audit_id}/retry", response_model=AuditResult)
async def retry(audit_id: str, actor=Depends(reviewer)):
    cfg = config(actor.tenant_id, audit_id)
    result = await app.state.db.get(actor.tenant_id, audit_id)
    if not result:
        raise HTTPException(404, "Audit not found")
    try:
        async with app.state.db.lease(actor.tenant_id, audit_id):
            result = await app.state.db.get(actor.tenant_id, audit_id)
            if result.status not in {"PROCESSING", "FAILED", "PENDING_APPROVAL"}:
                raise HTTPException(409, "Completed audits cannot be retried")
            snapshot = await app.state.graph.aget_state(cfg)
            if not snapshot.values:
                raise HTTPException(409, "No checkpoint available; submit a new audit")
            if snapshot.interrupts:
                await app.state.db.save(snapshot.values, "PENDING_APPROVAL")
                return await app.state.db.get(actor.tenant_id, audit_id)
            return await execute(actor.tenant_id, audit_id, None)
    except HTTPException:
        raise
    except RuntimeError:
        raise HTTPException(409, "Audit already being processed") from None
    except Exception:
        raise HTTPException(502, "Recovery failed; inspect service configuration") from None
