import math

from jsonschema import Draft202012Validator

from .common import read_json
from .media_scanner import unique_records


def clip_frames(clip, fps):
    return round((clip["source_out"] - clip["source_in"]) / clip["speed"] * fps)


def validate_plan(plan, manifest, settings, project, *, output_fps=None):
    schema = read_json(settings.path("plan_schema"))
    errors = sorted(Draft202012Validator(schema).iter_errors(plan), key=lambda error: str(error.path))
    if errors:
        error = errors[0]
        raise ValueError(f"Edit plan schema {error.json_path}: {error.message}")
    if plan["project_id"] != project:
        raise ValueError("Edit plan belongs to another project")
    numbers = [plan["target_duration"], plan["expected_duration"]]
    numeric_fields = ("source_in", "source_out", "timeline_position", "speed",
                      "original_audio_volume", "background_music_volume")
    for clip in plan["clips"]:
        numbers.extend(clip[field] for field in numeric_fields)
        numbers.append(clip["transition"]["duration"])
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("Edit plan contains non-finite numbers")
    records = unique_records(manifest)
    if plan["music"] and records.get(plan["music"]["media_id"], {}).get("kind") != "music":
        raise ValueError("Music must refer to a scanned file in the music folder")
    fps = output_fps if output_fps is not None else settings.data["output"]["fps"]
    position = 0
    previous_frames = 0
    previous_overlap = 0
    ranges = {}
    for order, clip in enumerate(plan["clips"], 1):
        source = records.get(clip["media_id"])
        if source is None or source["kind"] == "music":
            raise ValueError(f"Clip {order} references an unavailable visual source")
        start, end = clip["source_in"], clip["source_out"]
        duration = source["metadata"]["duration"]
        if clip["order"] != order or start >= end:
            raise ValueError(f"Clip {order} has invalid order or timestamps")
        if source["kind"] == "photo" and (start != 0 or end > 600):
            raise ValueError(f"Clip {order} has an invalid photo timeline")
        if duration is not None and end > duration + 1e-6:
            raise ValueError(f"Clip {order} exceeds source duration")
        frames = clip_frames(clip, fps)
        if frames <= 0:
            raise ValueError(f"Clip {order} is shorter than one output frame")
        transition = clip["transition"]
        length = round(transition["duration"] * fps)
        transition_type = transition["type"]
        overlap = length if transition_type == "crossfade" else 0
        if transition_type == "cut" and length != 0:
            raise ValueError(f"Clip {order} has a cut with duration")
        if transition_type != "cut" and (length <= 0 or length * 2 >= frames):
            raise ValueError(f"Clip {order} has a transition longer than its usable interval")
        if overlap and (order == 1 or overlap * 2 >= previous_frames
                        or overlap + previous_overlap >= previous_frames):
            raise ValueError(f"Clip {order} has an invalid overlap with the previous clip")
        position -= overlap
        if not math.isclose(clip["timeline_position"], position / fps, abs_tol=0.0005):
            raise ValueError(f"Clip {order} has an inconsistent timeline position")
        used = ranges.setdefault(clip["media_id"], [])
        if any(start < previous_end - 1e-6 and end > previous_start + 1e-6
               for previous_start, previous_end in used):
            raise ValueError(f"Clip {order} repeats a source interval")
        used.append((start, end))
        position += frames
        previous_frames, previous_overlap = frames, overlap
    if not math.isclose(plan["expected_duration"], position / fps, abs_tol=0.0005):
        raise ValueError("Expected duration differs from the validated timeline")
    return records
