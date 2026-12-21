CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS media_files (
    id TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, kind TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS project_media (
    project_id TEXT NOT NULL REFERENCES projects(id),
    media_id TEXT NOT NULL REFERENCES media_files(id),
    path TEXT NOT NULL,
    PRIMARY KEY (project_id, path)
);
CREATE INDEX IF NOT EXISTS project_media_lookup ON project_media(project_id, media_id);
CREATE TABLE IF NOT EXISTS media_metadata (
    media_id TEXT NOT NULL REFERENCES media_files(id), probe_version TEXT NOT NULL,
    data TEXT NOT NULL, PRIMARY KEY (media_id, probe_version)
);
CREATE TABLE IF NOT EXISTS analysis_cache (
    project_id TEXT NOT NULL REFERENCES projects(id),
    media_id TEXT NOT NULL REFERENCES media_files(id), cache_key TEXT NOT NULL,
    analysis_version TEXT NOT NULL, data TEXT NOT NULL,
    PRIMARY KEY (project_id, media_id, cache_key)
);
CREATE TABLE IF NOT EXISTS scenes (
    project_id TEXT NOT NULL, media_id TEXT NOT NULL, cache_key TEXT NOT NULL,
    ordinal INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
    PRIMARY KEY (project_id, media_id, cache_key, ordinal),
    FOREIGN KEY (project_id, media_id, cache_key) REFERENCES analysis_cache ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS keyframes (
    project_id TEXT NOT NULL, media_id TEXT NOT NULL, cache_key TEXT NOT NULL,
    timestamp REAL NOT NULL, path TEXT NOT NULL, metrics TEXT NOT NULL,
    PRIMARY KEY (project_id, media_id, cache_key, timestamp),
    FOREIGN KEY (project_id, media_id, cache_key) REFERENCES analysis_cache ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS transcripts (
    project_id TEXT NOT NULL, media_id TEXT NOT NULL, cache_key TEXT NOT NULL,
    ordinal INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (project_id, media_id, cache_key, ordinal),
    FOREIGN KEY (project_id, media_id, cache_key) REFERENCES analysis_cache ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS moment_scores (
    project_id TEXT NOT NULL, media_id TEXT NOT NULL, cache_key TEXT NOT NULL, data TEXT NOT NULL,
    PRIMARY KEY (project_id, media_id, cache_key),
    FOREIGN KEY (project_id, media_id, cache_key) REFERENCES analysis_cache ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS edit_plans (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    digest TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (project_id, digest)
);
CREATE TABLE IF NOT EXISTS render_history (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    plan_id INTEGER NOT NULL REFERENCES edit_plans(id),
    output TEXT NOT NULL, state TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS quality_reports (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    render_id INTEGER NOT NULL REFERENCES render_history(id), data TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS user_feedback (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    data TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS token_usage (
    id INTEGER PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
    batch_digest TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (project_id, batch_digest, model)
);
