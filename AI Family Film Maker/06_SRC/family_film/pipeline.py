import os
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from time import perf_counter
from uuid import uuid4

from .ai_handoff import annotations_for, export_packet
from .analysis import analyze
from .common import read_json, write_json
from .config import read_yaml
from .database import Database
from .edit_plan_validator import validate_plan
from .media_scanner import scan, unique_records, verify_sources
from .moment_scorer import SEMANTIC_FIELDS, score
from .quality_validator import review
from .renderer import render
from .story_planner import make_plan
from .subtitle_generator import cues_for, write_srt


@contextmanager
def project_lock(path):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError("Another command is working on this project") from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError("Another command is working on this project") from error
            yield


class Pipeline:
    def __init__(self, settings, project):
        self.settings = settings
        self.project = project
        settings.prepare(project)
        self.work = settings.project_directory("workspace", project)
        self.output = settings.project_directory("output", project)
        self.logs = settings.project_directory("logs", project)
        self.db = Database(settings)
        self.db.register_project(project)
        self.manifest_path = self.work / "metadata" / "manifest.json"
        self.analysis_path = self.work / "analysis" / "analysis.json"
        self.plan_path = self.work / "edit_plans" / "edit_plan.json"
        self.latest = self.output / "reports" / "latest_render.json"

    def log(self, kind, record):
        write_json(self.logs / kind / f"{uuid4().hex}.json", {
            "time": datetime.now(timezone.utc).isoformat(), **record,
        })

    @property
    def ffmpeg(self):
        return self.settings.tool("ffmpeg")

    @property
    def ffprobe(self):
        return self.settings.tool("ffprobe")

    def manifest(self):
        if not self.manifest_path.is_file():
            raise ValueError("No media manifest. Run scan first.")
        return read_json(self.manifest_path)

    def current_analysis(self):
        if not self.analysis_path.is_file():
            raise ValueError("No analysis report. Run analyze first.")
        data = read_json(self.analysis_path)
        current = unique_records(self.manifest())
        originals = {media_id for media_id, item in current.items() if item["kind"] != "music"}
        analyzed = {item["media_id"] for item in data["items"]} | {
            item["media_id"] for item in data["failures"]
        }
        if originals != analyzed:
            raise ValueError("Media changed since analysis. Run analyze again.")
        weights = read_yaml(self.settings.path("weights"))
        return annotations_for(self.work, data, weights)

    def scan(self):
        return scan(self.settings, self.db, self.project, self.work, self.ffmpeg, self.ffprobe)

    def analyze(self, speech=None):
        if speech is None:
            speech = self.settings.data["analysis"]["transcribe"]
        return analyze(
            self.settings, self.db, self.project, self.work, self.ffmpeg, self.manifest(), speech,
        )

    def make_plan(self, preset, duration, music, rights_confirmed):
        analysis = self.current_analysis()
        manifest = self.manifest()
        selection = None
        if music:
            if not rights_confirmed:
                raise ValueError("Music requires --music-rights")
            path = (self.settings.path("input") / "music" / music).resolve()
            chosen = next(
                (item for item in manifest["records"] if item["kind"] == "music"
                 and self.settings.path("input") / item["path"] == path), None,
            )
            if chosen is None:
                raise ValueError("Music was not found under the scanned music folder")
            selection = {"media_id": chosen["media_id"], "rights_confirmed": True}
        plan = make_plan(
            self.project, preset, self.settings.preset(preset), analysis, self.settings.data,
            read_yaml(self.settings.path("weights")), self.settings.preferences(), duration, selection,
        )
        return self.save_plan(plan)

    def save_plan(self, plan):
        validate_plan(plan, self.manifest(), self.settings, self.project)
        current_file = self.plan_path
        if current_file.is_symlink():
            raise ValueError("Edit plan must not be a symbolic link")
        self.db.save_plan(self.project, plan)
        write_json(current_file, plan)
        return plan

    def load_plan(self):
        if not self.plan_path.is_file():
            raise ValueError("No saved edit plan. Run plan or import-plan first.")
        return read_json(self.plan_path)

    def render(self, retry=False):
        started = perf_counter()
        plan, manifest = self.load_plan(), self.manifest()
        records = validate_plan(plan, manifest, self.settings, self.project)
        if verify_sources(self.settings.path("input"), manifest):
            raise ValueError("Source hashes changed. Run scan and review the edit plan.")
        if plan["subtitles"]["mode"] != "off":
            if not self.analysis_path.is_file():
                raise ValueError("Subtitle rendering requires a saved analysis report")
            analysis = read_json(self.analysis_path)
            cues = cues_for(plan, analysis, self.settings.data["output"]["fps"])
        else:
            cues = []
        plan_id = self.db.save_plan(self.project, plan)
        name = f"film-{plan_id:04d}-{uuid4().hex[:10]}"
        extension = self.settings.data["output"]["container"]
        target = self.output / "drafts" / f"{name}.{extension}"
        temp = self.work / "temp" / f"{name}.{extension}"
        try:
            render(self.ffmpeg, self.settings, self.work, temp, plan, records, cues, retry)
            if verify_sources(self.settings.path("input"), manifest):
                raise ValueError("A source changed during rendering")
            shutil.move(temp, target)
        except (OSError, RuntimeError, ValueError):
            self.db.render(self.project, plan_id, target.name, "failed")
            raise
        finally:
            temp.unlink(missing_ok=True)
        if cues:
            write_srt(self.work / "subtitles" / f"{name}.srt", cues)
        render_id = self.db.render(self.project, plan_id, target.name, "draft")
        details = {
            "render_id": render_id, "file": target.name, "plan": plan, "cues": cues,
            "manifest": manifest, "render_settings": self.settings.data["output"],
        }
        write_json(self.latest, details)
        self.log("performance", {"command": "render", "seconds": round(perf_counter() - started, 3)})
        return target

    def validate(self):
        if not self.latest.is_file():
            raise ValueError("No completed draft. Run render first.")
        details = read_json(self.latest)
        target = self.output / "drafts" / details["file"]
        manifest, plan = details["manifest"], details["plan"]
        settings = {**self.settings.data, "output": details["render_settings"]}
        try:
            validate_plan(plan, manifest, self.settings, self.project, output_fps=settings["output"]["fps"])
        except ValueError:
            continuity = False
        else:
            continuity = True
        report = review(
            self.ffmpeg, self.ffprobe, target, plan, settings, details["cues"],
            verify_sources(self.settings.path("input"), manifest), continuity=continuity,
        )
        report_path = self.output / "reports" / f"{target.stem}.json"
        final = self.output / "final" / target.name
        if report["passed"] and not final.exists():
            with NamedTemporaryFile(dir=final.parent, suffix=".partial", delete=False) as output:
                temporary = final.with_name(os.path.basename(output.name))
            try:
                shutil.copyfile(target, temporary)
                temporary.replace(final)
            finally:
                temporary.unlink(missing_ok=True)
        report.update(report=report_path.name, film=final.name if report["passed"] else None)
        write_json(report_path, report)
        self.db.report(self.project, details["render_id"], report)
        return report

    def run(self, preset, duration, music, rights, speech=None):
        self.scan()
        analysis = self.analyze(speech)
        plan = self.make_plan(preset, duration, music, rights)
        retries = self.settings.data["quality"]["max_retries"]
        for attempt in range(retries + 1):
            try:
                self.render(retry=attempt > 0)
                report = self.validate()
            except (RuntimeError, OSError) as error:
                self.log("errors", {"stage": "render_or_validate", "attempt": attempt + 1,
                                    "reason": str(error).splitlines()[0]})
                if attempt == retries:
                    raise
                continue
            if report["passed"]:
                break
            self.log("errors", {"stage": "quality", "attempt": attempt + 1,
                                "failed_checks": [key for key, value in report["checks"].items() if not value]})
            if not report["checks"]["sources_unchanged"]:
                break
        return {"analysis": {
            "items": len(analysis["items"]), "cache_hits": analysis["cache_hits"],
            "failures": len(analysis["failures"]),
        }, "clips": len(plan["clips"]), "quality": report}

    def packet(self, media_ids):
        return export_packet(
            self.work, self.project, self.current_analysis(), self.settings.preferences(),
            self.db.feedback(self.project), self.settings, self.db, media_ids,
        )

    def import_annotations(self, data):
        if not isinstance(data, dict):
            raise ValueError("Provide an object keyed by full Media ID")
        items = {item["media_id"]: item for item in self.current_analysis()["items"]}
        path = self.work / "analysis" / "annotations.json"
        existing = read_json(path) if path.exists() else {}
        weights = read_yaml(self.settings.path("weights"))
        for media_id, factors in data.items():
            if media_id not in items or not isinstance(factors, dict) or set(factors) - set(SEMANTIC_FIELDS):
                raise ValueError("Invalid Media ID or semantic factor")
            score(weights, None, None, factors)
            existing[media_id] = {"cache_key": items[media_id]["cache_key"], "factors": factors}
        write_json(path, existing)
        return len(data)
