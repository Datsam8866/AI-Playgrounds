import json
import sqlite3
from contextlib import closing, contextmanager

from .common import fingerprint


class Database:
    def __init__(self, settings):
        self.path = settings.path("database")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        schema = settings.path("schema").read_text(encoding="utf-8")
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(schema)
            for migration in sorted(settings.path("migrations").glob("*.sql")):
                version = int(migration.name.split("_", 1)[0])
                if version <= db.execute("PRAGMA user_version").fetchone()[0]:
                    continue
                script = migration.read_text(encoding="utf-8")
                db.executescript(f"BEGIN IMMEDIATE;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys = ON")
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def transaction(self):
        with closing(self.connect()) as db, db:
            yield db

    def register_project(self, project):
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO projects (id) VALUES (?)", (project,))

    def save_scan(self, project, records, version):
        with self.transaction() as db:
            db.execute("DELETE FROM project_media WHERE project_id = ?", (project,))
            for item in records:
                db.execute("INSERT OR IGNORE INTO media_files VALUES (?, ?, ?)", (
                    item["media_id"], item["sha256"], item["kind"],
                ))
                db.execute("INSERT OR REPLACE INTO media_metadata VALUES (?, ?, ?)", (
                    item["media_id"], version, json.dumps(item["metadata"]),
                ))
                db.execute("INSERT INTO project_media VALUES (?, ?, ?)", (
                    project, item["media_id"], item["path"],
                ))

    def media_metadata(self, media_id, version):
        with self.transaction() as db:
            row = db.execute(
                "SELECT data FROM media_metadata WHERE media_id=? AND probe_version=?",
                (media_id, version),
            ).fetchone()
        return json.loads(row["data"]) if row else None

    def cache(self, project, media_id, key):
        with self.transaction() as db:
            row = db.execute(
                "SELECT data FROM analysis_cache WHERE project_id=? AND media_id=? AND cache_key=?",
                (project, media_id, key),
            ).fetchone()
        return json.loads(row["data"]) if row else None

    def save_analysis(self, project, media_id, key, version, data):
        ids = (project, media_id, key)
        with self.transaction() as db:
            db.execute("DELETE FROM analysis_cache WHERE project_id=? AND media_id=? AND cache_key=?", ids)
            db.execute("INSERT INTO analysis_cache VALUES (?, ?, ?, ?, ?)", (
                *ids, version, json.dumps(data, ensure_ascii=False),
            ))
            db.executemany("INSERT INTO scenes VALUES (?, ?, ?, ?, ?, ?)", [
                (*ids, index, scene["start"], scene["end"])
                for index, scene in enumerate(data["scenes"])
            ])
            db.executemany("INSERT INTO keyframes VALUES (?, ?, ?, ?, ?, ?)", [
                (*ids, frame["timestamp"], frame["path"], json.dumps(frame["metrics"]))
                for frame in data["frames"]
            ])
            db.executemany("INSERT INTO transcripts VALUES (?, ?, ?, ?, ?, ?, ?)", [
                (*ids, index, row["start"], row["end"], row["text"])
                for index, row in enumerate(data["transcript"])
            ])
            db.execute("INSERT INTO moment_scores VALUES (?, ?, ?, ?)", (*ids, json.dumps(data["score"])))

    def save_plan(self, project, plan):
        digest = fingerprint(plan)
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO edit_plans (project_id, digest, data) VALUES (?, ?, ?)", (
                project, digest, json.dumps(plan, ensure_ascii=False),
            ))
            return db.execute(
                "SELECT id FROM edit_plans WHERE project_id=? AND digest=?", (project, digest),
            ).fetchone()["id"]

    def render(self, project, plan_id, output, state):
        with self.transaction() as db:
            return db.execute(
                "INSERT INTO render_history (project_id, plan_id, output, state) VALUES (?, ?, ?, ?)",
                (project, plan_id, str(output), state),
            ).lastrowid

    def report(self, project, render_id, report):
        with self.transaction() as db:
            db.execute("INSERT INTO quality_reports (project_id, render_id, data) VALUES (?, ?, ?)", (
                project, render_id, json.dumps(report),
            ))

    def feedback(self, project, data=None):
        with self.transaction() as db:
            if data is not None:
                db.execute("INSERT INTO user_feedback (project_id, data) VALUES (?, ?)", (
                    project, json.dumps(data, ensure_ascii=False),
                ))
            rows = db.execute(
                "SELECT data FROM user_feedback WHERE project_id=? ORDER BY id DESC LIMIT 3", (project,),
            ).fetchall()
        return [json.loads(row["data"]) for row in rows]

    def tokens(self, project, digest, model, input_tokens=None, output_tokens=None):
        with self.transaction() as db:
            db.execute(
                """INSERT INTO token_usage (project_id, batch_digest, model, input_tokens, output_tokens)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT(project_id, batch_digest, model) DO UPDATE SET
                   input_tokens=COALESCE(excluded.input_tokens, token_usage.input_tokens),
                   output_tokens=COALESCE(excluded.output_tokens, token_usage.output_tokens)""",
                (project, digest, model, input_tokens, output_tokens),
            )
