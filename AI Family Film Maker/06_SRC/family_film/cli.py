import argparse
import importlib.util
import json
import os
import platform
import shutil
import sqlite3
import sys
from pathlib import Path
from time import perf_counter

from .cache_manager import dependency_versions
from .common import command, read_json
from .config import Settings
from .pipeline import Pipeline, project_lock


def parser_for():
    parser = argparse.ArgumentParser(prog="python -m family_film")
    parser.add_argument("--root", default=os.environ.get("FAMILY_FILM_ROOT", "."))
    parser.add_argument("--config", help="Settings YAML, relative to --root or absolute")
    parser.add_argument("--project", default="default")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Check the local environment")
    sub.add_parser("scan", help="Scan and hash read-only media")
    for name in ("analyze", "run"):
        task = sub.add_parser(name)
        task.add_argument("--transcribe", action=argparse.BooleanOptionalAction, default=None)
    for name in ("plan", "run"):
        task = sub.add_parser(name) if name == "plan" else sub.choices[name]
        task.add_argument("--preset", default="daily_life")
        task.add_argument("--duration", type=float, help="Target seconds")
        task.add_argument("--music", help="Filename relative to the input music folder")
        task.add_argument("--music-rights", action="store_true", help="Confirm rights to the selected music")
    render = sub.add_parser("render", help="Render the existing plan without analysis")
    render.add_argument("--reuse-plan", action="store_true", help="Explicitly use the saved plan (the default)")
    sub.add_parser("validate", help="Check the latest draft and export it if it passes")
    for name in ("import-plan", "import-annotations"):
        sub.add_parser(name).add_argument("file", type=Path)
    ai = sub.add_parser("gpt-packet", help="Make a private, local GPT review packet")
    ai.add_argument("--prepare-private-packet", action="store_true",
                    help="Confirm local packaging of selected frames and transcript excerpts")
    ai.add_argument("--media-id", action="append", help="Limit a second pass to these exact Media IDs")
    sub.add_parser("feedback").add_argument("file", type=Path)
    tokens = sub.add_parser("token-usage")
    tokens.add_argument("packet", type=Path)
    tokens.add_argument("--model", required=True)
    tokens.add_argument("--input", type=int)
    tokens.add_argument("--output", type=int)
    return parser


def preflight(settings):
    tools = {}
    ready = True
    for name in ("ffmpeg", "ffprobe"):
        try:
            executable = settings.tool(name)
            version = command(executable, "-version").stdout.splitlines()[0]
            tools[name] = {"path": executable, "version": version}
        except (ValueError, RuntimeError) as error:
            tools[name] = str(error)
            ready = False
    gpu = None
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        try:
            gpu = command(nvidia, "--query-gpu=name", "--format=csv,noheader").stdout.strip().splitlines()
        except RuntimeError:
            gpu = None
    modules = {name: importlib.util.find_spec(name) is not None for name in (
        "yaml", "jsonschema", "PIL", "cv2", "scenedetect", "faster_whisper",
    )}
    existing_directory = next(path for path in (settings.runtime_root, *settings.runtime_root.parents)
                              if path.is_dir())
    report = {
        "os": platform.platform(), "python": platform.python_version(),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "nvidia_gpu": gpu,
        "free_bytes": shutil.disk_usage(existing_directory).free, "tools": tools,
        "runtime_root": str(settings.runtime_root), "input_root": str(settings.path("input")),
        "packages": dependency_versions(), "modules": modules,
        "local_whisper_model": (settings.path("model") / "model.bin").is_file(),
        "core_ready": ready and all(modules[key] for key in ("yaml", "jsonschema", "PIL")),
        "speech_ready": modules["faster_whisper"] and (settings.path("model") / "model.bin").is_file(),
    }
    return report, 0 if report["core_ready"] else 1


def execute(pipeline, args):
    name = args.command
    if name == "scan":
        data = pipeline.scan()
        return {"files": len(data["records"]), "duplicates": sum(row["duplicate"] for row in data["records"]),
                "skipped": len(data["skipped"]), "manifest": str(pipeline.manifest_path)}, 0
    if name == "analyze":
        data = pipeline.analyze(args.transcribe)
        return {key: data[key] for key in ("cache_hits", "new_analyses", "contact_sheets")} | {
            "failures": len(data["failures"]), "report": str(pipeline.analysis_path),
        }, int(bool(data["failures"]))
    if name in {"plan", "run"}:
        values = (args.preset, args.duration, args.music, args.music_rights)
        if name == "plan":
            data = pipeline.make_plan(*values)
            return {"plan": str(pipeline.plan_path), "clips": len(data["clips"]),
                    "duration": data["expected_duration"]}, 0
        data = pipeline.run(*values, speech=args.transcribe)
        return data, 0 if data["quality"]["passed"] and not data["analysis"]["failures"] else 1
    if name == "render":
        return {"draft": str(pipeline.render())}, 0
    if name == "validate":
        data = pipeline.validate()
        return data, 0 if data["passed"] else 1
    if name == "import-plan":
        pipeline.save_plan(read_json(args.file))
        return {"plan": str(pipeline.plan_path)}, 0
    if name == "import-annotations":
        return {"annotations": pipeline.import_annotations(read_json(args.file))}, 0
    if name == "gpt-packet":
        if not args.prepare_private_packet:
            raise ValueError("Packet contains private images and excerpts. Use --prepare-private-packet to generate it locally.")
        return {"packet_directory": str(pipeline.packet(args.media_id)), "uploaded": False}, 0
    if name == "feedback":
        data = read_json(args.file)
        if not isinstance(data, dict) or not isinstance(data.get("notes"), str):
            raise ValueError("Feedback JSON requires a notes string")
        pipeline.db.feedback(pipeline.project, data)
        return {"recorded": True}, 0
    packet = read_json(args.packet)
    if packet.get("project_id") != pipeline.project or "batch_digest" not in packet:
        raise ValueError("Token usage must reference a packet for this project")
    if any(value is not None and value < 0 for value in (args.input, args.output)):
        raise ValueError("Token counts must be nonnegative")
    pipeline.db.tokens(pipeline.project, packet["batch_digest"], args.model, args.input, args.output)
    return {"recorded": True}, 0


def main(argv=None):
    args = parser_for().parse_args(argv)
    try:
        settings = Settings(args.root, args.config)
        if args.command == "check":
            report, status = preflight(settings)
        else:
            pipeline = Pipeline(settings, args.project)
            with project_lock(pipeline.work / ".lock"):
                started = perf_counter()
                try:
                    report, status = execute(pipeline, args)
                    pipeline.log("execution", {"command": args.command, "status": status})
                    pipeline.log("performance", {"command": args.command,
                                                  "seconds": round(perf_counter() - started, 3)})
                except (ImportError, KeyError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                    pipeline.log("errors", {"command": args.command, "type": type(error).__name__})
                    raise
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return status
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        print(f"family_film: {error}", file=sys.stderr)
        return 1
