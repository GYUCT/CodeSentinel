CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS diagnostic_sessions (
    session_id VARCHAR(64) PRIMARY KEY,
    mode VARCHAR(32) NOT NULL,               -- FAULT_DIAGNOSIS | PR_SECURITY_AUDIT
    status VARCHAR(32) NOT NULL,             -- RUNNING | ACHIEVED | FAILED | LIMIT_HALTED
    goal_condition TEXT,
    consecutive_blocks INT NOT NULL DEFAULT 0,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    total_latency_ms BIGINT NOT NULL DEFAULT 0,
    final_report JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id BIGSERIAL PRIMARY KEY,
    doc_id VARCHAR(64) NOT NULL,
    component_tag VARCHAR(64) NOT NULL,      -- mysql | redis | rocketmq | spring_tx | concurrency
    error_signature VARCHAR(128),            -- 精确错误码/异常类名
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(1024) NOT NULL,
    content_tsv tsvector NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_component ON knowledge_chunks (component_tag);
CREATE INDEX IF NOT EXISTS idx_kb_vec_hnsw ON knowledge_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_kb_tsv_gin ON knowledge_chunks USING gin (content_tsv);

CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id VARCHAR(64) PRIMARY KEY,
    session_id VARCHAR(64),
    workflow_name VARCHAR(64) NOT NULL,
    input_snapshot JSONB NOT NULL,
    status VARCHAR(32) NOT NULL,             -- RUNNING | COMPLETED | FAILED | BUDGET_EXCEEDED
    tokens_used INT NOT NULL DEFAULT 0,
    token_budget INT NOT NULL DEFAULT 50000,
    journal_path VARCHAR(255) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS session_trace_spans (
    span_id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL,
    turn_index INT NOT NULL DEFAULT 0,
    stage VARCHAR(48) NOT NULL,              -- RAG | COMPACT | WORKER_LLM | HOOK_TOOL | GOAL_JUDGE
    action_name VARCHAR(128) NOT NULL,
    duration_ms BIGINT NOT NULL DEFAULT 0,
    token_delta INT NOT NULL DEFAULT 0,
    is_error BOOLEAN NOT NULL DEFAULT FALSE,
    detail JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_trace_session ON session_trace_spans (session_id, turn_index);

