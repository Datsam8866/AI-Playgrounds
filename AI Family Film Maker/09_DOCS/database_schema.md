# Database schema

The main schema is 04_DATABASE/schema.sql. Numbered SQL migrations run in order using SQLite PRAGMA user_version. Connections enable foreign keys and use transactions for scan, analysis, migration, and history updates.

- projects, project_media, media_files, media_metadata hold project membership and reusable stream metadata.
- analysis_cache, scenes, keyframes, transcripts and moment_scores hold versioned analysis by project, Media ID and cache key.
- edit_plans saves unique validated JSON plan versions per project. render_history and quality_reports preserve render and inspection results.
- user_feedback stores recent editorial notes. token_usage stores confirmed counts by project, packet and model. NULL means Unknown.

The source hash, tool versions, analysis configuration and the actual local model files contribute to cache identity. Removing local project keyframes invalidates their cache hit. Keep the SQLite file, WAL files, and analysis workspace together if moving the private workspace.
