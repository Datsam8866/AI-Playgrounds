CREATE INDEX IF NOT EXISTS render_history_project ON render_history(project_id, id);
CREATE INDEX IF NOT EXISTS quality_reports_render ON quality_reports(render_id);
CREATE INDEX IF NOT EXISTS feedback_project ON user_feedback(project_id, id);
