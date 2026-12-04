# Guardrailed Invoice Auditor

A tenant-scoped invoice review application built with FastAPI, Docling, LangGraph, LlamaIndex, and Qdrant. Upload a company contract, audit an invoice against retrieved clauses, and review cases that cannot be automatically approved. A same-origin browser workspace exposes **Upload Company Contract**, **Audit Invoice**, and **Human Approval Queue** without a frontend build step or external JavaScript dependencies.

Models extract fields and compare evidence. Python `Decimal` arithmetic and explicit workflow gates decide whether human review is required. Durable graph checkpoints preserve progress across interruptions; approval is a recorded decision, not a payment instruction.

**Scope:** this is invoice-to-contract review, not a BNB reporting application, accounting ledger, FX service, tax calculator, or regulatory-compliance product. There is no original-document download route, extracted-field correction UI, reranker, or MCP integration in this application. It makes no zero-error, 95%-accuracy, fraud-detection, or compliance guarantee. Extraction and evidence matching can be wrong even when arithmetic is consistent.

**Verification:** dependency installation, `pip check`, application imports, and the Docker image build passed. The suite passed **109 tests with no xfails** both on Windows/Python 3.12 and inside the Linux/Python 3.11 runtime container (one embedded-Qdrant payload-index warning). Non-root execution and CPU-only PyTorch were verified inside that image. Real Docling conversion with live providers and hosted deployment remain unverified. See [Verification and contributing](#verification-and-contributing) for the test boundary and CI checks.

## Contents

- [Architecture](#architecture)
- [Audit rules](#audit-rules)
- [Docker quickstart](#docker-quickstart)
- [Host quickstart with SQLite](#host-quickstart-with-sqlite)
- [Model providers](#model-providers)
- [Browser workflow](#browser-workflow)
- [API](#api)
- [Recovery and concurrency](#recovery-and-concurrency)
- [Configuration](#configuration)
- [Security and limitations](#security-and-limitations)
- [Operations and troubleshooting](#operations-and-troubleshooting)
- [Cloud and Coday](#cloud-and-coday)
- [Project layout](#project-layout)
- [Verification and contributing](#verification-and-contributing)

## Architecture

Docling runs **inside the API process**, with conversion offloaded through `asyncio.to_thread`. It is not a separate `docling-serve` container or HTTP service. The parser serializes access to its converter with an async semaphore and a thread lock; cancellation does not release the converter while a thread is still using it. RAG operations use a similar serialized thread-offload pattern.

```mermaid
flowchart LR
    Browser[Same-origin browser workspace] -->|X-API-Key and multipart uploads| API[FastAPI API]
    subgraph Process[Application process]
        API --> Parser[Docling in a worker thread]
        API --> Graph[LangGraph audit workflow]
        Parser --> Document[Markdown and structured document]
        Document --> Graph
        Document --> RAG[LlamaIndex structure-aware indexing]
        Graph --> Math[Decimal validation]
        Graph --> RAG
        Graph --> Model[Structured generation client]
    end
    RAG --> Embeddings[Ollama / OpenAI / TEI embeddings]
    RAG --> Qdrant[(Qdrant contracts collection)]
    Model --> LLM[Ollama / OpenAI-compatible chat]
    API --> DB[(SQLite or PostgreSQL audit records)]
    Graph --> DB
    Graph --> Checkpoints[(Durable LangGraph checkpoints)]
    API --> Uploads[(Persistent sensitive uploads)]
    Graph -->|Interrupt for review| Browser
```

Contracts are chunked using Docling's `HierarchicalChunker`, preserving heading/caption context. Paragraph pieces are bounded to 6,000 characters; oversized tables are rejected rather than split. LlamaIndex embeds chunks into Qdrant's `contracts` collection using the named `text-dense` cosine vector. Startup validates dimensions, cosine distance, and keyword payload indexes for `tenant_id` and `document_id`. Retrieval requests the top five matches with a mandatory tenant filter and checks the tenant again on returned hits. This is dense retrieval, not hybrid search or reranking.

FastAPI's lifespan initializes the relational database, opens/setups the durable checkpoint saver, calls `rag.start()`, creates the model client and lazy parser, and compiles the workflow against that saver. An `AsyncExitStack` closes resources at shutdown. A per-process semaphore permits two concurrent contract/audit submissions. `/health/live` is process liveness; `/health/ready` executes database `SELECT 1` and a Qdrant HTTP collections probe, not a successful model response or a warm Docling parser. Readiness returns HTTP 503 on dependency failure and explicitly reports `model_providers_probed: false` when ready.

### Workflow

```mermaid
flowchart TD
    Start([Uploaded invoice]) --> Parse[parse_invoice: Docling]
    Parse --> Extract[extract_fields: schema-validated model output]
    Extract --> Validate[deterministic_validate: Decimal arithmetic]
    Validate --> Retrieve[retrieve_contract: tenant-scoped top 5]
    Retrieve --> Compare[audit_compare: discrepancies and citation validation]
    Compare --> Gate{Any review gate triggered?}
    Gate -->|No| Auto[automatic approval]
    Gate -->|Yes| Interrupt[human_approval: durable interrupt]
    Interrupt --> Pending[PENDING_APPROVAL]
    Pending --> Decision[Reviewer decision with mandatory notes]
    Decision --> Finalize[finalize: persist APPROVED or REJECTED]
    Auto --> Finalize
    Parse -. Failure .-> Failed[FAILED / recoverable processing state]
    Extract -. Failure .-> Failed
    Retrieve -. Failure .-> Failed
    Compare -. Failure .-> Failed
    Failed -. Reviewer retry .-> Resume[Resume existing checkpoint]
    Pending -. Reconcile saved interrupt .-> Pending
    Resume -.-> Parse
```

The retry arrow is conceptual: the API resumes a checkpoint at its saved graph position, not necessarily at parsing. A saved human interrupt is reconciled to `PENDING_APPROVAL` without supplying a decision. If no checkpoint values exist, retry returns HTTP 409 and instructs the caller to submit a new audit.

### Sequence

```mermaid
sequenceDiagram
    actor User as Uploader / Reviewer
    participant UI as Browser
    participant API as FastAPI
    participant Graph as LangGraph
    participant Parser as In-process Docling thread
    participant Provider as Model / Embedding providers
    participant Q as Qdrant
    participant Store as Audit DB + Checkpoints
    User->>UI: Connect using API key
    UI->>API: GET /api/me
    API-->>UI: Server-assigned tenant and role
    UI->>API: POST /api/contracts (file)
    API->>Parser: Parse local upload
    Parser-->>API: Structured document + markdown
    API->>Provider: Embed structural chunks
    API->>Q: Store tenant-scoped evidence
    API-->>UI: Document name + chunk count
    UI->>API: POST /api/audits (file)
    API->>Store: Create PROCESSING record / claim lease
    API->>Graph: Invoke workflow with upload path
    Graph->>Parser: Parse invoice
    Graph->>Provider: Extract structured invoice
    Graph->>Graph: Validate printed arithmetic
    Graph->>Provider: Embed retrieval query
    Graph->>Q: Retrieve with tenant filter
    Q-->>Graph: Evidence with citation IDs
    Graph->>Provider: Compare invoice with evidence
    Graph->>Store: Save graph checkpoints
    alt Review required
        Graph-->>API: Durable human interrupt
        API->>Store: Persist PENDING_APPROVAL snapshot
        API-->>UI: Audit result with flags and citations
        User->>UI: Review evidence; enter notes and decision
        UI->>API: POST /api/audits/{id}/approval
        API->>Store: Claim lease and verify transition
        API->>Graph: Resume with decision and server reviewer identity
        Graph->>Store: Finalize APPROVED / REJECTED
    else No review gate
        Graph->>Store: Finalize APPROVED automatically
        API-->>UI: Audit result
    end
```

## Audit rules

The graph checks the values extracted from the document; it does not silently repair them.

| Check | Actual rule |
| --- | --- |
| Subtotal | Flag if `abs(sum(line.amount) - subtotal) > Decimal("0.01")`. |
| Total | Flag if `abs(subtotal + tax - total) > Decimal("0.01")`. |
| Each line | Flag if `abs(quantity * unit_price - amount) > Decimal("0.01")`. |
| Amount threshold | Require review when `total > 5000` in the invoice's stated currency. No FX conversion. |
| Contract evidence | Missing evidence requires manual verification. |
| Model comparison | Any discrepancy, uncertainty, missing evidence IDs, or IDs outside the supplied citation set requires review. |
| Human decision | A reviewer may approve despite noted errors; notes are mandatory and the original flags remain meaningful. |

The inequalities are **strict**: exactly `0.01` difference does not trigger an arithmetic flag; exactly `5000` does not trigger the amount gate alone. Other gates can still require review. The threshold is a fixed code rule, not a configurable USD policy. The currency schema checks three uppercase letters, not membership in an authoritative ISO currency registry.

Invoice schema validation rejects unknown fields, non-finite numbers, negative prices/amounts, zero or negative quantities, and empty line lists. It permits at most 500 line items. Consequently, credit notes, negative adjustments, discounts represented as negative lines, and more complex tax structures need explicit design changes rather than assumptions of support. Matching arithmetic does not prove that OCR read the printed values correctly or that a contract is valid/current.

## Docker quickstart

Prerequisites: Git, Docker Engine/Desktop running with Compose v2, Python **3.11 or 3.12**, and a reachable model provider. The image uses Python 3.11. Host OCR requires Tesseract with English language data; Docker installs it. Run project commands from the repository root.

```sh
git clone https://github.com/Hard-system/guardrailed-invoice-auditor.git
cd guardrailed-invoice-auditor
```

Create secrets using the appropriate Python launcher:

```sh
# POSIX (python3.12 is also suitable)
python3.11 scripts/bootstrap.py
```

```powershell
# Windows PowerShell
py -3.12 scripts/bootstrap.py
```

Bootstrap exclusively creates `.env`; it refuses to overwrite an existing file or run outside the project root. It generates a PostgreSQL password, Qdrant secret, and reviewer/uploader keys for fictional tenant `demo-company`. The reviewer key is printed once; both keys remain in the secret `AUTH_TOKENS` map. Store them securely. Do not commit `.env` or paste its contents into tickets. POSIX creation uses mode `0600`; Windows users must restrict access with filesystem ACLs.

For local Ollama, install/start Ollama separately and pull both models:

```sh
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
docker compose up -d --build
docker compose ps
docker compose logs app
```

Open **http://127.0.0.1:8000** and connect using the reviewer key. The UI must be served by the API at `/`, not opened as `file://`. The app and Qdrant ports are published only on IPv4 loopback; PostgreSQL has no published port.

**Host networking:** containers use `http://host.docker.internal:11434`; Compose adds the Linux `host-gateway` mapping. Host Ollama bound only to loopback may not accept connections through the gateway. Configure `OLLAMA_HOST` in the environment of the Ollama server process to an interface reachable from Docker (for example `0.0.0.0:11434`), restart that server, and firewall access to trusted clients. Do not expose unauthenticated Ollama publicly. Alternatively use an authenticated reachable model service and change both relevant base URLs. This image does not configure GPU acceleration.

**Online/offline behavior:** building downloads OS packages and Python dependencies. Docling is initialized lazily on first parse; with downloads enabled it can fetch layout/table artifacts then. Docker does not bundle those artifacts or pull Ollama models. First conversion can therefore be slow or fail despite healthy readiness checks. Parsing is CPU-only, with two accelerator threads, English Tesseract OCR, and table structure extraction. Provider/model memory, context limits, network access, and downloads determine latency; no universal hardware or timing guarantee is implied.

## Host quickstart with SQLite

This runs the API on the host and only Qdrant in Docker, without starting PostgreSQL. Bootstrap first so `AUTH_TOKENS` and the shared Qdrant key exist. Install Tesseract and verify `tesseract --version`; on Debian/Ubuntu use `sudo apt-get install tesseract-ocr tesseract-ocr-eng`. On Windows, install Tesseract with English data and put its executable on `PATH`.

Pydantic settings load `.env`, but **process environment values override that file**. Override the generated Docker paths and service URLs before launching Uvicorn. Merely relying on the backend's SQLite defaults is insufficient because bootstrap writes PostgreSQL URLs.

### PowerShell

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d qdrant
$env:DATABASE_URL = 'sqlite+aiosqlite:///./data/audit.db'
$env:CHECKPOINT_URL = 'sqlite:///./data/checkpoints.db'
$env:QDRANT_URL = 'http://127.0.0.1:6333'
$env:UPLOAD_DIR = './data/uploads'
$env:DOCLING_ARTIFACTS_PATH = ''
$env:LLM_PROVIDER = 'ollama'
$env:LLM_BASE_URL = 'http://127.0.0.1:11434'
$env:EMBEDDING_PROVIDER = 'ollama'
$env:EMBEDDING_BASE_URL = 'http://127.0.0.1:11434'
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### POSIX

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
docker compose up -d qdrant
export DATABASE_URL='sqlite+aiosqlite:///./data/audit.db'
export CHECKPOINT_URL='sqlite:///./data/checkpoints.db'
export QDRANT_URL='http://127.0.0.1:6333'
export UPLOAD_DIR='./data/uploads'
export DOCLING_ARTIFACTS_PATH=''
export LLM_PROVIDER='ollama'
export LLM_BASE_URL='http://127.0.0.1:11434'
export EMBEDDING_PROVIDER='ollama'
export EMBEDDING_BASE_URL='http://127.0.0.1:11434'
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The database/checkpoint helpers create parent directories. Keep `ALLOW_MODEL_DOWNLOADS=true` for this online example. These relative SQLite paths are for host execution; container absolute equivalents are `sqlite+aiosqlite:////data/audit.db` and `sqlite:////data/checkpoints.db`. The shared Qdrant key is still loaded from `.env`. Use another shell for sample generation or API calls while Uvicorn runs. Close the shell or unset overrides before returning to the full Compose stack, since Compose interpolation also prefers the process environment.

## Model providers

Generation and embeddings are independently configurable. Bootstrap and Compose explicitly default `EMBEDDING_PROVIDER` to `ollama`; switching `LLM_PROVIDER` alone does not switch embeddings in this deployment. Direct backend configuration with `EMBEDDING_PROVIDER` omitted falls back to `LLM_PROVIDER`. Set the provider explicitly for reproducible deployments; do not set it to an empty string, which is not a valid configured provider.

| Purpose | Provider | Base URL example | Appended endpoint |
| --- | --- | --- | --- |
| Generation | `ollama` | `http://host.docker.internal:11434` | `/api/chat` |
| Generation | `openai` | `https://api.openai.com/v1` | `/chat/completions` |
| Embeddings | `ollama` | `http://host.docker.internal:11434` | `/api/embed` |
| Embeddings | `openai` | `https://api.openai.com/v1` | `/embeddings` |
| Embeddings | `tei` | `http://host.docker.internal:8080` | `/embed` |

Use host loopback URLs instead of `host.docker.internal` for host execution. Base URLs must be HTTP(S), without embedded credentials, query strings, or fragments. Do not append the final endpoint yourself or add `/v1` to native Ollama/TEI URLs. Credentials use bearer headers. Redirects and ambient proxy environment configuration are disabled in the provider clients.

### OpenAI cloud mode

Set these values in `.env`, retaining separately generated database, Qdrant, and app authentication secrets:

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4.1-mini
LLM_API_KEY=REPLACE_WITH_SECRET
EMBEDDING_PROVIDER=openai
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
EMBEDDING_API_KEY=REPLACE_WITH_SECRET
```

`gpt-4.1-mini` is an example for the strict JSON-schema Chat Completions integration; confirm current account/model availability. An OpenAI-compatible endpoint must support the actual request dialect (`response_format` strict JSON schema, `max_completion_tokens`, temperature, and non-streaming chat). Compatibility is not implied by an `/v1` URL alone. The embedding adapter validates output dimensions but does not send an OpenAI `dimensions` parameter, so use the model's actual default output size.

**Before switching:** an existing 768-dimensional collection will fail startup under 1536-dimensional configuration. Back up evidence, deliberately rebuild/reindex into compatible storage, and upload contracts again. Even a same-dimensional model change requires reindexing: startup cannot detect semantic incompatibility between two different models of equal dimension. Do not delete a populated collection as a troubleshooting shortcut.

### TEI or mixed providers

Keep either supported generation provider and point embeddings at a separately provisioned Hugging Face Text Embeddings Inference server:

```dotenv
EMBEDDING_PROVIDER=tei
EMBEDDING_BASE_URL=http://host.docker.internal:8080
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
EMBEDDING_DIMENSIONS=768
EMBEDDING_API_KEY=
```

This assumes the TEI server was actually started with `BAAI/bge-base-en-v1.5` and returns 768-dimensional vectors. TEI receives `{"inputs": [...]}` at `/embed`; the app does not select/download that server's model or send `EMBEDDING_MODEL` in this request. Configure authentication and the model at the TEI deployment. No TEI service is included in Compose, and the app does not call TEI reranking endpoints.

Supported combinations include Ollama chat + Ollama embeddings, OpenAI chat + OpenAI embeddings, OpenAI chat + local Ollama embeddings, and either chat provider + TEI embeddings. Each endpoint, key, model, dimension, and network path must match its own provider. Local embeddings do not keep invoices private if generation sends invoice/contract content to a cloud provider.

## Browser workflow

Generate fictional, selectable-text PDFs from the supplied sample text:

```sh
# Use the project virtual environment's Python; ReportLab is in requirements.txt.
python scripts/generate_samples.py
```

For an unactivated Windows virtual environment, substitute `.\.venv\Scripts\python.exe`; on POSIX substitute `.venv/bin/python`. The generator refuses to overwrite existing PDFs. Source `.txt` files are examples, not supported parser uploads.

1. Open `http://127.0.0.1:8000`, enter a reviewer key, and connect. The server supplies your tenant and role; there is no tenant selector.
2. In **Upload Company Contract**, upload `samples/company_contract.pdf` and confirm an indexed chunk count before auditing.
3. In **Audit Invoice**, submit `samples/invoice.pdf`: two consulting days at USD 1,000 and one USD 500 support package give USD 2,500 subtotal, USD 500 fictional tax, and USD 3,000 total.
4. Submit `samples/invoice_review.pdf`: four consulting days and two support packages give USD 5,000 subtotal, USD 1,000 tax, and USD 6,000 total. The amount gate requires human review even if extracted prices match.
5. Inspect invoice JSON, discrepancies, retrieved citations, and trace. A low-value sample can still require review when extraction or comparison is uncertain; samples are not deterministic assertions.
6. In **Human Approval Queue**, inspect the evidence, enter a reason (at most 4,000 characters under the server schema), acknowledge the review, and approve or reject. Explicitly describe any override of flagged errors.

The queue polls every 15 seconds while visible, pauses during decisions, and preserves unsaved notes/acknowledgements across refreshes. Non-pending results have disabled decision controls. The upload result is a submission snapshot, not a continuously refreshed individual status. Recovery/get-by-ID routes are not wired into this UI. There is no correction form or original-file viewer/download action.

The browser keeps the API key only in JavaScript memory, not local/session storage, cookies, or URLs. Connecting clears the key input. Disconnecting clears results and queue and aborts browser requests; it does not undo accepted server work. Reloading requires reconnection. Browser extensions, compromised scripts, host compromise, and password-manager behavior remain risks.

All examples are fictional; the 20% tax assumption is demonstration data, not tax or legal advice. `APPROVED` is not an instruction to pay.

## API

Protected routes use `X-API-Key`, matched against the server's identity map with `secrets.compare_digest`. Uploaders and reviewers may upload contracts/invoices and fetch a tenant-scoped audit by ID. Listing, retry, and approval require the reviewer role. These checks are enforced by FastAPI dependencies, with tenant filtering in DB queries and retrieval independently of UI visibility. Invalid keys return 401; insufficient role returns 403; missing, invalid-ID, or foreign-tenant audits return 404.

| Method and path | Request / role | Result |
| --- | --- | --- |
| `GET /` | Browser | Same-origin review workspace. |
| `GET /api/me` | Authenticated | `{tenant_id, role}`. |
| `POST /api/contracts` | Multipart `file`; uploader or reviewer | `{document_name, chunks}`. |
| `POST /api/audits` | Multipart `file`; uploader or reviewer | `AuditResult`, after request-bound workflow execution/interrupt. |
| `GET /api/audits?pending=true` | Reviewer | Pending audit list; DB service limits lists to the latest 100 records. |
| `GET /api/audits/{id}` | Uploader or reviewer | Tenant-scoped current `AuditResult`. |
| `POST /api/audits/{id}/retry` | Reviewer; no new upload | Recover `PROCESSING` / `FAILED` / `PENDING_APPROVAL` from a checkpoint; reconcile saved interrupts. |
| `POST /api/audits/{id}/approval` | Reviewer; JSON decision and notes | Resume pending review and return `AuditResult`. |
| `GET /health/live` | Unauthenticated probe | Process liveness. |
| `GET /health/ready` | Unauthenticated probe | DB + Qdrant readiness, not model availability. |

Interactive OpenAPI documentation is available at `/docs` (schema at `/openapi.json`). There are no original-download or invoice-correction endpoints.

`AuditResult` contains `id`, `document_name`, `status`, `invoice`, `discrepancies`, `contract_citations`, `requires_human_review`, `reviewer_at`, `reviewer_notes`, `created_at`, and `trace`. Statuses are `PROCESSING`, `PENDING_APPROVAL`, `APPROVED`, `REJECTED`, and `FAILED`; `invoice` may be null before extraction. HTTP errors use FastAPI's `{detail: ...}` shape; validation details can be structured rather than a string.

**Inspect the JSON status, not just HTTP success:** a caught processing failure in `POST /api/audits` persists and returns an `AuditResult` with `status: "FAILED"` and **HTTP 200**. This is different from malformed uploads (400/413/415), contract indexing failures (502), or retry/approval failures (409/502). A 200 response alone does not mean approval or successful extraction.

Example approval body:

```json
{"decision":"approved","notes":"Reviewed the cited price clause; explicitly accept the noted discrepancy for this invoice."}
```

The server schema requires notes of 1-4,000 characters and rejects client-supplied identity fields. The browser additionally trims whitespace and requires an acknowledgement; that checkbox is not part of the API payload or a substitute for server validation. The current UI allows up to 10,000 characters, so longer notes can be rejected by the server. API callers should supply meaningful notes, not whitespace; the server's length check is not a semantic justification check. The server assigns the UTC reviewer timestamp and the first 16 hexadecimal characters of the API key's SHA-256 fingerprint as reviewer ID, **not the raw token**. The graph records that fingerprint in the decision trace.

For example, in POSIX, with a key supplied securely in your shell environment:

```sh
curl -H "X-API-Key: $AUDITOR_API_KEY" \
  -F 'file=@samples/invoice.pdf' http://127.0.0.1:8000/api/audits
curl -H "X-API-Key: $AUDITOR_API_KEY" \
  'http://127.0.0.1:8000/api/audits?pending=true'
```

Avoid putting literal keys in shell history or publishing verbose HTTP traces. In Windows PowerShell use `curl.exe` rather than the `curl` alias, with `$env:AUDITOR_API_KEY` for the header value.

## Recovery and concurrency

Audit execution is **request-bound**, not dispatched to a durable background worker. Checkpoints make progress recoverable, but do not schedule work after a restart. A failed connection does not establish whether work completed; the browser intentionally does not automatically retry mutations.

Reviewer recovery works as follows:

1. Fetch the tenant-scoped audit by ID, or list tenant audits, before deciding what to retry.
2. Retry `PROCESSING`, `FAILED`, or `PENDING_APPROVAL` under a DB lease. Completed audits return HTTP 409; retry never substitutes for a reviewer decision.
3. If checkpoint values are absent, return HTTP 409 (`No checkpoint available; submit a new audit`). The route does not reconstruct initial input from disk or silently create another audit.
4. If the snapshot has a saved interrupt, persist/reconcile its values as `PENDING_APPROVAL` and return without resuming. Otherwise call `ainvoke(None, config=...)` and reconcile the resulting graph/DB state. Use the approval route to submit an actual decision.

The graph implements durable `interrupt()` and finalization, and the DB implements cross-process lease claims. Checkpoint and audit-record writes are not one atomic transaction; the retry path supports reconciliation when saved graph progress is ahead of the relational snapshot. Service failures during recovery return 502 rather than proving a terminal audit outcome; inspect current state before another attempt.

Leases are one hour, use UTC ISO timestamps, and release only when the stored lease token matches the holder's token. There is no heartbeat, renewal, fencing check in `save()`, or external scheduler in the inspected code. A crashed process can leave a lease until expiry; work lasting beyond one hour can overlap a later claimant. Use a single deployment node, synchronized clocks, bounded execution, and conservative concurrency. Per-process parser/RAG locks do not impose a global resource limit across multiple workers. These controls do not establish exactly-once execution or cross-client submission idempotency.

**Upload retention:** accepted raw invoices remain on sensitive persistent disk after processing, including success or workflow failure, so checkpoints referring to their upload paths can recover after restart. Malformed, empty, and oversized files rejected by upload validation are removed. Contract uploads are deleted in the indexing handler's `finally` block after success or indexing/parsing failure; contract evidence remains in Qdrant. Neither successful invoice processing nor browser disconnect is a deletion policy. Operators must define retention and deletion for invoices, checkpoints, audit data, and vectors together, and preserve their own contract source copies for reindexing.

**Indexing rollback:** if batched index construction raises an exception, RAG issues a Qdrant deletion filtered by **both `tenant_id` and `document_id`**, with `wait=True`, to remove that upload's partial vectors before propagating the failure. Tests cover this scoped cleanup with embedded Qdrant. It is compensating cleanup, not an atomic transaction: a Qdrant outage, cleanup failure, or process termination can still leave partial evidence. Reconcile tenant/document-scoped vectors after such failures and avoid blindly reuploading duplicates. There is no operator cleanup endpoint.

## Configuration

`.env.example` is documentation, not working secrets. Bootstrap writes usable local secrets. Compose explicitly passes its listed settings; it does not forward arbitrary `.env` values into the app. Host settings load `.env` with process-environment precedence.

| Setting | Default / purpose |
| --- | --- |
| `POSTGRES_USER`, `POSTGRES_DB` | Bootstrap: `auditor`; initialize a new PostgreSQL volume. |
| `POSTGRES_PASSWORD` | Generated secret; mandatory in Compose, no usable example default. |
| `DATABASE_URL` | Bootstrap: `postgresql+psycopg://USER:PASSWORD@postgres:5432/DB`; host default: `sqlite+aiosqlite:///./data/audit.db`. |
| `CHECKPOINT_URL` | Bootstrap: `postgresql://USER:PASSWORD@postgres:5432/DB`; host default: `sqlite:///./data/checkpoints.db`. |
| `QDRANT_URL` | Compose fixes `http://qdrant:6333`; host quickstart overrides to `http://127.0.0.1:6333`. |
| `QDRANT_API_KEY` | Optional in backend settings, required by Compose; same key protects Qdrant and authenticates the app. |
| `LLM_PROVIDER` | `ollama` or `openai`; default `ollama`. |
| `LLM_BASE_URL`, `LLM_MODEL` | Compose/bootstrap: `http://host.docker.internal:11434`, `qwen2.5:7b`. Host backend URL default uses localhost. |
| `LLM_API_KEY` | Empty for local Ollama; bearer secret for authenticated generation. |
| `EMBEDDING_PROVIDER` | `ollama`, `openai`, or `tei`; explicit `ollama` in bootstrap/Compose; inherits LLM provider only when omitted in direct settings. |
| `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | Compose/bootstrap: `http://host.docker.internal:11434`, `nomic-embed-text`. Independent from generation. |
| `EMBEDDING_DIMENSIONS` | `768`; actual response and collection size must match. Allowed configuration range: 1-65,536. |
| `EMBEDDING_API_KEY` | Separate bearer secret for embeddings, if required. |
| `AUTH_TOKENS` | Required JSON map from secrets of at least 32 characters to `{tenant_id, role}`; roles `uploader` / `reviewer`. Bootstrap quotes JSON for dotenv parsing. |
| `UPLOAD_DIR` | Compose fixes `/data/uploads`; host override `./data/uploads`. |
| `DOCLING_ARTIFACTS_PATH` | Empty means no explicit local artifact directory. Container example `/data/models/docling`; a host directory is not automatically mounted. |
| `ALLOW_MODEL_DOWNLOADS` | `true`; `false` requires a provisioned Docling artifact directory. Does not provision Ollama/TEI models. |

URL-encode manually chosen database passwords; do not reuse a secret across unrelated services. Bootstrap generates URL-safe passwords. For managed Qdrant, change the fixed Compose URL in your own deployment override or configure the application directly. Full Compose still depends on PostgreSQL even if you select SQLite URLs; the host quickstart avoids starting it by selecting only `qdrant`.

Offline Docling requires the layout model directory named from its repository ID (slashes replaced by `--`) and accurate TableFormer artifacts under `docling-project--docling-models/model_artifacts/tableformer/accurate`, including configuration and nonempty weights. Provision using the installed Docling version's documented artifact tooling, mount to the configured path, set `ALLOW_MODEL_DOWNLOADS=false`, and test real parsing without network. This is not a general network-denial switch: provider calls and OS/dependency downloads need separate controls.

## Security and limitations

The threat model includes malicious documents, prompt injection, stolen API keys, cross-tenant evidence leakage, compromised providers, and denial of service through parsing/inference. The current implementation is a foundation for controlled deployments, not a security certification.

- **Identity:** static bearer keys are demo authentication, not SSO or a user lifecycle system. Tenant/role mapping must remain server-side. Use TLS, least privilege, secret management, revocation, and rotation. Fingerprinted reviewer IDs are pseudonymous and may change on rotation; define attribution requirements separately.
- **Evidence:** tenant-filtered dense search and a returned-hit tenant check reduce leakage risk. Top-five retrieval can miss relevant terms or mix conflicting versions from the same tenant. There is no implemented contract effective-date/version selection or deterministic vendor-to-contract binding.
- **Prompt injection:** prompts label documents as untrusted data, schemas reject extra fields, and generation rejects refusals/incomplete output/tool calls. Models have no application tools. These measures do not prove a model ignored hostile document instructions or that supported citation IDs justify its conclusions.
- **Hostile parsing:** remote Docling services/plugins are disabled; external DOCX relationships (including hyperlinks and linked images/templates) and XML declarations are rejected. Nonroot/thread-offloaded parsing is not a sandbox; parser/native-library vulnerabilities and decompression/resource exhaustion remain threats.
- **Bounds:** the upload handler caps each file at `15 * 1024 * 1024` bytes, validates signatures, sanitizes names, and accepts PDF, DOCX, PNG, and `.jpg` (not `.jpeg`, despite parser-level support). DOCX is limited to 2,000 ZIP entries and 60 MiB declared expanded size; relationship XML is capped at 2,000,000 bytes. Conversion is limited to 100 pages; markdown and serialized Docling document each to 200,000 characters. RAG chunks are at most 6,000 characters, not tokens; oversized tables are rejected. These checks are not universal pre-parse memory bounds.
- **Ingress/body limits:** FastAPI/Starlette may parse and spool a large multipart body before authentication dependencies and the upload handler's file-size check/capacity semaphore run. The 15 MiB per-file limit is not a maximum HTTP body limit. Enforce a total request-body cap (with multipart overhead), connection/time limits, and rate limits at a trusted proxy; the app has no rate limiter.
- **Provider limits:** requests use a 120-second budget, bounded responses (2 MB generation, 16 MB embeddings), and embedding batches of 16. Large but allowed documents can still exceed a model context window. There is no general provider retry policy, malware scan, rate limiter, or inference scheduler implied by these bounds.
- **Human overrides:** approval can accept known discrepancies. Mandatory notes and traces do not provide immutable/tamper-evident audit storage, four-eyes separation, or legally sufficient signoff. Database administrators can modify persisted records.
- **Privacy:** raw uploads, extracted values, citations, embeddings, checkpoints, and traces may contain financial/personal data. Cloud generation receives invoice text and retrieved clauses; cloud embeddings receive contract chunks and queries. Review provider region, retention, egress, permissions, encryption, and legal basis before use.
- **Browser:** document/server content uses `textContent`, not HTML interpretation, and no external fonts/scripts/analytics are loaded. These choices do not protect against a compromised origin, extension, host, or token holder.

## Operations and troubleshooting

### Health and storage

```sh
docker compose ps
docker compose logs --tail 100 app
docker compose logs --tail 100 qdrant
curl http://127.0.0.1:8000/health/live
curl http://127.0.0.1:8000/health/ready
```

The Dockerfile probes `/health/live`; Compose overrides that probe with `/health/ready`, a 180-second start period, and three retries. Startup depends on PostgreSQL and Qdrant service health. The Qdrant probe uses Bash `/dev/tcp` against `/readyz`, not curl. HTTP readiness does not test chat, embedding output, or OCR/model provisioning. An unhealthy running container is not automatically restarted by Compose's restart policy.

| Symptom | Check / action |
| --- | --- |
| Docker engine unavailable | Start Docker Desktop/Engine and confirm `docker version` reaches the server. |
| Compose rejects empty variables | Run bootstrap once; do not use `.env.example` as working secrets. |
| API import/build fails | Use Python 3.11/3.12, install pinned requirements into the selected environment, run `python -m pip check`, and inspect build logs/disk availability. |
| Host API cannot reach DB/Qdrant | Apply all host overrides above; Docker service DNS names do not resolve as host services. |
| Ollama connection refused from app | Check listener binding, gateway mapping, firewall, and both provider URLs. |
| Ready but first audit fails | Verify pulled Ollama models, embedding dimensions, Tesseract/English data, artifact permissions, download access, and model context limits. |
| Collection configuration mismatch | Restore a compatible embedding config or perform a backed-up, explicit reindex; do not mix vectors. |
| Offline artifact validation fails | Verify configured directory and the selected layout/TableFormer configs and weights for the installed Docling version. |
| `/data` permission denied | Named/bind storage must be writable by UID/GID 10001; never fix with world-writable production storage. |
| Decision rejected | Confirm reviewer role, pending state, nonempty notes of at most 4,000 characters, and no active lease. |
| Audit stuck after restart | Inspect current state and lease expiry; use reviewer retry to resume/reconcile a checkpoint. No checkpoint returns 409 and requires an explicit new submission. |
| Audit upload returned 200 but failed | Inspect JSON `status`; processing exceptions return `FAILED`, not an HTTP error or approval. |
| Failed contract leaves search hits | Rollback is attempted automatically; after cleanup failure/outage/process termination, reconcile partial vectors by tenant/document ID. |

`app_data` persists `/data`, including uploads and model caches, and SQLite files if selected. The image runs as UID/GID 10001 and sets `HOME`, `XDG_CACHE_HOME`, `HF_HOME`, and `TORCH_HOME` under `/data`. New named volumes inherit image directory ownership; pre-existing volumes/bind mounts may not. `postgres_data` and `qdrant_data` persist relational and vector stores.

### Backup, retention, and upgrades

- Back up relational audit records, graph checkpoints, Qdrant collections, retained invoices, operator-held contract originals, and configuration/model identifiers consistently. Quiesce mutations for coordinated snapshots. For SQLite, stop writers and use a proper SQLite backup mechanism or copy complete settled databases, accounting for WAL files.
- Use PostgreSQL-supported dumps/backups and Qdrant-supported snapshots, with encrypted off-host copies and restore drills. Protect the token map separately; do not include raw secrets in public diagnostics. Restores must preserve tenant identity and vector/model compatibility.
- Define upload/checkpoint/vector retention before use. Do not manually remove uploads for recoverable audits; graph retries may need them. There is no integrated retention job or deletion UI. Reconcile document vectors and graph state when deleting sensitive data.
- `docker compose down` retains named volumes. **`docker compose down --volumes` destroys them**; it is not routine cleanup. Do not remove all volumes to repair one failed model configuration.
- PostgreSQL initialization environment values apply to new volumes only. Editing `.env` does not rotate an existing DB password; rotate the database credential and both connection URLs together. Rotate API/Qdrant/provider keys through a coordinated process and restart the relevant clients.
- Pin and review tested dependency versions and container digests; the supplied image tags are mutable and are not a full reproducibility lock. A requirements manifest alone is not proof of a fully locked transitive environment. Test Docling/provider schema compatibility, back up before upgrades, and plan schema migrations; `metadata.create_all` creates missing tables but does not migrate existing columns.

### Production checklist

- Terminate TLS at a trusted ingress; set proxy trust, access controls, request-body limits, upload/inference deadlines, rate limits, and resource quotas deliberately. Keep DB, Qdrant, and model servers private.
- Replace/manage static demo credentials appropriately; verify authorization on every main route and test tenant isolation, reviewer-only transitions, and server-generated fingerprint attribution.
- Deploy on one node with durable shared paths, synchronized UTC clocks, and bounded concurrency until lease renewal/fencing and worker architecture are designed and tested.
- Validate backups/restores, retention/erasure, encryption, provider privacy, and failure recovery with representative sensitive-document policies.
- Scan dependencies/images, isolate hostile parsing further where needed, and monitor sanitized errors, processing duration, queue depth, lease conflicts, and provider/vector failures without logging keys or full documents.
- Run the main-layer integration tests, long-request/cancellation/restart tests, and an end-to-end smoke audit before exposing the service. Health checks and sample PDFs are not substitutes for these checks.

## Cloud and Coday

A cloud deployment needs a Dockerfile build on port 8000, verified health endpoints, secret injection, durable writable storage, PostgreSQL/checkpoint connectivity, Qdrant, and reachable authenticated providers. Laptop `host.docker.internal` URLs do not work as cloud model services; use the OpenAI example or separately deployed private Ollama/TEI services. Match checkpoint and async database URL dialects to the actual database. If the platform cannot run Compose, provision PostgreSQL and Qdrant separately and configure the app directly.

The public [Coday site](https://coday.io) and [docs](https://coday.io/docs), checked on 2026-12-04, describe GitHub-connected deployment, a security gate, HTTPS, managed Postgres/auth/storage, and dashboard/MCP workflows. Their docs label CLI and REST API references as coming soon. These are provider statements, not a tested deployment or security guarantee for this repository. No Coday deployment, SDK integration, MCP operation, commit, or push was performed.

Verify current support for this Python Docker build, persistent `/data`, multi-service networking/Qdrant, CPU/RAM budgets, and long request timeouts before selecting the platform. Managed auth/storage is not automatically integrated with `AUTH_TOKENS` or local uploads. Coday's advertised worker service does not turn this app's request-bound audits into durable jobs. Do not invent deployment commands, imply certification, or assume a security gate makes hostile document processing safe.

## Project layout

```text
.
|-- README.md
|-- .env.example                  # Documentation; bootstrap creates secret .env
|-- docker-compose.yml            # App + PostgreSQL + Qdrant
|-- Dockerfile                    # Python 3.11, nonroot, CPU Tesseract
|-- requirements.txt              # Pinned direct dependencies, not a full lock
|-- pyproject.toml                # Pytest configuration
|-- .github/
|   |-- workflows/ci.yml          # Python checks and separate Docker build
|   `-- dependabot.yml            # Weekly pip, Docker, and Actions updates
|-- app/
|   |-- main.py                   # Lifespan, HTTP routes, auth, uploads, recovery
|   |-- config.py                 # Settings, identities, env precedence
|   |-- schemas.py                # Invoice, comparison, decision, result schemas
|   |-- graph/
|   |   |-- state.py              # Checkpointed audit state
|   |   `-- workflow.py           # Extraction, math, evidence, interrupt, finalize
|   |-- services/
|   |   |-- db.py                 # SQLAlchemy audit records and checkpoint savers
|   |   |-- llm.py                # Structured chat and independent embeddings
|   |   |-- parser.py             # In-process Docling thread and OCR
|   |   `-- rag.py                # Structural chunks and tenant-scoped vectors
|   `-- static/index.html         # Three-tab browser workspace
|-- samples/                      # Fictional text; PDFs generated locally
|-- tests/                        # API, validation, durable workflow tests
`-- scripts/
    |-- bootstrap.py              # Exclusive secret generation
    `-- generate_samples.py       # ReportLab demonstration PDFs
```

The runtime entry point is `app.main:app`. The API serves the browser workspace and handles request-bound processing; it does not require a separate frontend or Docling service.

## Verification and contributing

Use Python 3.11 or 3.12 in a virtual environment. Install requirements and run checks with the same interpreter:

```sh
python -m pip install -r requirements.txt
python -m pytest
python -m pip check
python -m compileall -q app scripts tests
python -c "import app.main, app.services.rag, app.services.parser"
```

**Local results:** requirements installation, `pip check`, and application imports passed on Python 3.12; the current suite returned **109 passed, no xfails**, with one warning that embedded-Qdrant payload indexes have no effect. Tests exercise HTTP authorization/tenant isolation, upload guards and cleanup, mandatory decision notes and fingerprint attribution, leases, real SQLite checkpoints and graph interrupts/resumes, and embedded-Qdrant retrieval/rollback. API tests inject controlled parser/model/RAG implementations and intentionally do not run the production lifespan. They are not a real OCR/live-provider end-to-end test or validation of PostgreSQL/server-Qdrant deployment behavior.

**CI:** `.github/workflows/ci.yml` runs on pushes, pull requests, and manual dispatch. Its Python 3.11 job installs requirements, runs pytest, checks dependency consistency, compiles Python sources, and checks app imports. A separate Docker job builds the runtime image without starting services or pushing it. Model artifacts are lazy runtime downloads, not fetched by the build; base images, OS packages, and Python dependencies still require network and significant disk/time. The separate job has its own timeout so dependency-heavy builds do not consume the Python job's budget. Hosted CI has not yet been run, and a successful image build would not verify readiness or invoice processing.

The Dockerfile and Linux CI explicitly install the PyTorch CPU wheel from the official PyTorch index before the other requirements, avoiding unnecessary CUDA dependencies. Direct host installs can use the same first step when CPU-only deployment is desired.

**Container results:** the multi-stage image built successfully; all 109 tests also passed inside the Linux/Python 3.11 image. Application and Docling converter imports, UID 10001, and absence of CUDA in PyTorch passed runtime checks. **Real Docling parsing/live-provider end-to-end execution, PostgreSQL/server-Qdrant integration, and hosted deployment remain unverified.** Dependabot proposes weekly updates for pip, Docker, and GitHub Actions; review/test these changes, since pinned direct requirements do not lock all transitive dependencies or image digests.

Contributions should be small, preserve deterministic gates, avoid silent retries/corrections, and document API/configuration changes. Add focused tests for exact `0.01` and `5000` boundaries, line arithmetic, malformed/non-finite model output, unsupported citations, missing contract evidence, provider endpoint combinations and dimensions, and tenant isolation. Main-layer coverage must include upload rejection/retention, partial-vector cleanup, mandatory reviewer notes, token fingerprinting, conflicting decisions, lease expiry, checkpoint resume/no-checkpoint retry, restart recovery, and health checks independent of model availability. Use mocked providers for deterministic unit tests plus explicitly configured integration smoke tests; never commit secrets or real invoices.
