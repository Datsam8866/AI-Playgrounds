from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

from .audio_analyzer import inspect_audio
from .cache_manager import ANALYSIS_VERSION, analysis_key, cache_complete, dependency_versions, model_version
from .common import command, hash_file, write_json
from .config import read_yaml
from .keyframe_extractor import contact_sheet, extract
from .media_scanner import source_path, unique_records, verify_sources
from .moment_scorer import score
from .proxy_generator import create_proxy
from .quality_analyzer import visual_score
from .scene_detector import detect, sample_times
from .transcriber import Transcriber


def analyze(settings, db, project, work, ffmpeg, manifest, speech):
    config = {**settings.data["analysis"], "transcribe": speech}
    tools = dependency_versions()
    tools["ffmpeg"] = command(ffmpeg, "-version").stdout.splitlines()[0]
    model = model_version(settings.path("model")) if speech else None
    transcriber = Transcriber(settings.path("model"), config, ffmpeg, work / "temp") if speech else None
    weights = read_yaml(settings.path("weights"))
    records, failures, frames = [], [], []
    hits = 0
    input_root = settings.path("input")
    if verify_sources(input_root, manifest):
        raise ValueError("Sources changed since scanning. Scan again before analysis.")
    for item in unique_records(manifest).values():
        if item["kind"] == "music":
            continue
        media_id = item["media_id"]
        cache_config = {"analysis": config, "weights": weights, "metadata": item["metadata"]}
        key = analysis_key(item, cache_config, tools, model)
        data = db.cache(project, media_id, key)
        if cache_complete(data, work):
            hits += 1
        else:
            stamp = uuid4().hex[:12]
            destination = work / "keyframes" / f"{media_id[:16]}-{key[:12]}-{stamp}"
            destination.mkdir()
            try:
                source = source_path(input_root, item)
                data = analyze_item(config, weights, work, ffmpeg, item, source, destination, transcriber)
                if hash_file(source) != item["sha256"]:
                    raise ValueError("Source changed during analysis")
                db.save_analysis(project, media_id, key, ANALYSIS_VERSION, data)
            except (RuntimeError, ValueError, OSError) as error:
                failures.append({"media_id": media_id, "reason": str(error).splitlines()[0]})
                continue
        item_frames = [{**frame, "media_id": media_id} for frame in data["frames"]]
        frames.extend(item_frames)
        records.append({
            **data, "media_id": media_id, "kind": item["kind"], "frames": item_frames,
            "creation_time": item["metadata"]["creation_time"], "mtime_ns": item["mtime_ns"],
            "duration": item["metadata"]["duration"], "cache_key": key,
        })
    changed = verify_sources(input_root, manifest)
    if changed:
        raise ValueError(f"Sources changed since scanning ({len(changed)}). Scan again before continuing.")
    sheets = []
    for index in range(0, len(frames), 16):
        target = work / "contact_sheets" / f"sheet-{index // 16 + 1:04d}.jpg"
        contact_sheet(work, frames[index:index + 16], target)
        sheets.append(target.relative_to(work).as_posix())
    report = {
        "project_id": project, "analysis_version": ANALYSIS_VERSION,
        "cache_hits": hits, "new_analyses": len(records) - hits, "items": records,
        "failures": failures, "skipped": manifest["skipped"], "contact_sheets": sheets,
        "transcription_enabled": speech,
    }
    write_json(work / "analysis" / "analysis.json", report)
    write_json(work / "transcripts" / "transcripts.json",
               {item["media_id"]: item["transcript"] for item in records})
    return report


def analyze_item(config, weights, work, ffmpeg, item, source, destination, transcriber):
    duration = item["metadata"]["duration"]
    audio, transcript = None, []
    if item["kind"] == "video":
        with TemporaryDirectory(dir=work / "proxies", prefix="scene-") as directory:
            proxy = Path(directory) / "analysis.mp4"
            create_proxy(ffmpeg, source, proxy, item, config["proxy_width"])
            scenes, detector = detect(proxy, duration, ffmpeg, config)
        if item["metadata"]["audio"]:
            audio = inspect_audio(ffmpeg, source, duration, config)
            if transcriber:
                transcript = transcriber.run(source)
    else:
        scenes, detector = [], "still image"
    times = sample_times(scenes, duration, config["max_keyframes"], config["sample_interval"])
    frames = extract(ffmpeg, source, item, destination, work, times, config["frame_width"])
    return {
        "scenes": scenes, "scene_detector": detector, "frames": frames, "audio": audio,
        "transcript": transcript,
        "score": score(weights, visual_score(frames), audio["score"] if audio else None),
    }
