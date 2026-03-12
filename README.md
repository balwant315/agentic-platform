# Learnly — AI Tutor Backend

FastAPI + LangGraph backend powering the Learnly AI study buddy for Indian school students (Class 1–12). Covers all major syllabi (CBSE, ICSE, State boards) across subjects.

---

## Architecture

```
User (Flutter app)
       │
       ▼
FastAPI  /ask
       │
       ▼
LangGraph Runtime
       │
       ▼
  guardrail_node          ← keyword blocklist + LLM safety classifier
       │
       ├── blocked ──────► END   (returns refusal message)
       │
       └── allowed
              │
              ▼
       retriever_node     ← embed query → pgvector similarity search
              │
              ▼
          llm_node        ← Groq LLM with model-priority fallback
              │
              ▼
            END → JSON response
```

---

## Project Structure

```
uber_agent/
├── app/
│   ├── main.py                        # FastAPI app — admin endpoints + router wiring
│   │
│   ├── config/
│   │   └── settings.py                # All env vars, constants, shared Groq client singleton
│   │
│   ├── agents/
│   │   ├── state.py                   # AgentState TypedDict (shared graph state)
│   │   ├── graph.py                   # StateGraph builder + compiled agent_graph singleton
│   │   └── nodes/
│   │       ├── guardrail.py           # Node: keyword + LLM safety check
│   │       ├── retriever.py           # Node: pgvector RAG retrieval
│   │       └── llm.py                 # Node: Groq LLM call with model fallback
│   │
│   ├── api/
│   │   └── chat.py                    # /ask FastAPI router + session management
│   │
│   ├── services/
│   │   ├── db.py                      # Re-exports all DB functions (clean import path)
│   │   ├── rag_service.py             # Typed wrapper over document_store (embed + retrieve)
│   │   └── daily_learning_service.py  # Daily content: history, word, science fact, moral
│   │
│   ├── providers/                     # Daily learning content providers
│   │   ├── history_provider.py
│   │   ├── moral_provider.py
│   │   ├── science_provider.py
│   │   └── word_provider.py
│   │
│   ├── guardrails.py                  # Keyword blocklist + LLM classifier functions
│   ├── llm_adaptor.py                 # build_system_prompt + LLMAdapter (legacy, still used)
│   ├── vector_db.py                   # PostgreSQL + pgvector connection pool + all DB queries
│   ├── document_store.py              # OpenRouter embedding API + semantic_retrieve
│   └── ingest.py                      # PDF ingestion pipeline (chunking + embedding + upsert)
│
├── requirements.txt
├── render.yaml                        # Render.com deployment config
└── .env                               # Local secrets (never committed)
```

---

## LangGraph Flow

The agent is a compiled `StateGraph` that carries a single `AgentState` dict through all nodes.

| Node | Input read | Output written |
|---|---|---|
| `guardrail_node` | `question`, `history` | `blocked`, `blocked_by`, `block_reason` |
| `retriever_node` | `question`, `history` | `context`, `used_retrieval` |
| `llm_node` | `question`, `context`, `history`, `student_class`, `subject` | `answer`, `confidence`, `keywords`, `model_used`, token counts, `latency_seconds` |

If `guardrail_node` sets `blocked=True`, the graph routes directly to END — no retrieval or LLM call is made.

---

## API Endpoints

### Chat

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Send a question, receive a structured AI answer |
| `GET` | `/health` | Health check |
| `GET` | `/api/daily-learning` | Today's daily learning card (cached per day) |

**`POST /ask` request body:**
```json
{
  "question": "What is photosynthesis?",
  "session_id": "optional-uuid",
  "class": "8",
  "subject": "Science"
}
```

**`POST /ask` response:**
```json
{
  "structured_response": {
    "answer": "Photosynthesis is the process by which...",
    "confidence": "high",
    "keywords": ["Chlorophyll", "Light reactions", "Carbon cycle"]
  },
  "blocked": false,
  "used_retrieval": true,
  "model_used": "llama-3.3-70b-versatile",
  "prompt_tokens": 412,
  "completion_tokens": 198,
  "total_tokens": 610,
  "latency_seconds": 1.83,
  "session_id": "abc-123"
}
```

### Admin

All admin routes require `x-admin-token` header (obtained from `/admin/login`).

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/admin/login` | — | Login, receive session token |
| `POST` | `/admin/logout` | Admin | Invalidate session |
| `GET` | `/admin/stats` | Admin | Request stats + top IPs |
| `GET` | `/admin/documents` | Admin | List ingested documents (paginated) |
| `POST` | `/admin/upload` | Admin | Upload PDFs and trigger ingestion |
| `POST` | `/admin/ingest` | Admin | Re-run ingestion over existing files |
| `DELETE` | `/admin/documents/{id}` | Master admin | Delete a document + its chunks |
| `POST` | `/admin/users` | Master admin | Create a new admin user |
| `POST` | `/admin/set-initial-password` | Admin | Set password on first login |
| `POST` | `/admin/request-reset-code` | — | Request a password reset code |
| `POST` | `/admin/reset-with-code` | — | Reset password using the code |
| `GET` | `/admin/ingestion-status` | Admin | Check if ingestion is running |

---

## Guardrails

Two-stage pipeline on every request:

1. **Keyword blocklist** (instant, no API call) — regex word-boundary match against ~120 blocked terms covering profanity, sexual content, violence, drugs, gambling, and hacking.

2. **LLM classifier** (`llama-3.1-8b-instant`, 10 s timeout) — context-aware JSON verdict (`allowed` / `blocked`). Biology, anatomy, and NCERT curriculum topics are explicitly allowed. When in doubt the classifier allows the question.

---

## Model Fallback

The LLM node tries models in priority order, moving to the next on timeout, rate-limit, or API error:

| Priority | Model | Role |
|---|---|---|
| 1 | `llama-3.1-8b-instant` | Fast fallback (used while 70b quota is exhausted) |
| 2 | `llama-3.3-70b-versatile` | Primary — strongest reasoning |
| 3 | `qwen/qwen3-32b` | Secondary fallback |

Timeout per attempt: **30 seconds**.

---

## RAG Pipeline

1. **Embed** — query + last 2 user turns are joined and embedded via OpenRouter (`text-embedding-3-small`, 1536-dim).
2. **Search** — pgvector cosine similarity search returns top-3 chunks.
3. **Threshold** — if the nearest chunk distance ≥ 0.7, context is discarded and the LLM answers from parametric knowledge alone.
4. **Inject** — accepted chunks are joined and placed in the user prompt with an explicit instruction to ignore context if irrelevant.

---

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_...
NEON_DB_URL=postgresql://user:password@host/dbname?sslmode=require
OPENROUTER_API_KEY=sk-or-...
```

---

## Database Schema (PostgreSQL + pgvector)

```sql
-- Documents
CREATE TABLE documents (
    id          TEXT PRIMARY KEY,
    title       TEXT,
    source      TEXT,
    created_by  TEXT,
    updated_by  TEXT,
    created_on  TIMESTAMPTZ DEFAULT NOW(),
    updated_on  TIMESTAMPTZ DEFAULT NOW()
);

-- Chunks with vector embeddings
CREATE TABLE chunks (
    id          TEXT PRIMARY KEY,
    document_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
    content     TEXT,
    embedding   VECTOR(1536),
    created_by  TEXT,
    updated_by  TEXT,
    created_on  TIMESTAMPTZ DEFAULT NOW(),
    updated_on  TIMESTAMPTZ DEFAULT NOW()
);

-- Admin users
CREATE TABLE admin_users (
    username              TEXT PRIMARY KEY,
    password_hash         TEXT,
    must_change_password  BOOLEAN DEFAULT TRUE,
    type                  TEXT DEFAULT 'admin',   -- 'admin' | 'master_admin'
    last_login            TIMESTAMPTZ
);

-- Admin sessions
CREATE TABLE admin_sessions (
    token       TEXT PRIMARY KEY,
    username    TEXT,
    expires_at  TIMESTAMPTZ
);

-- Password reset codes
CREATE TABLE reset_codes (
    code        TEXT PRIMARY KEY,
    username    TEXT,
    expires_at  TIMESTAMPTZ,
    used        BOOLEAN DEFAULT FALSE
);
```

Enable pgvector:
```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE INDEX ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

---

## Local Development

```bash
# 1. Clone and enter project
cd uber_agent

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add .env file with the three keys above

# 5. Run the server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API is available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

---

## Deployment (Render)

The `render.yaml` configures a Render web service:

- **Build:** `pip install -r requirements.txt`
- **Start:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Set `GROQ_API_KEY`, `NEON_DB_URL`, and `OPENROUTER_API_KEY` as environment variables in the Render dashboard.
