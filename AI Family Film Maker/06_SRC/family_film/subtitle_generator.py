import re

from .common import write_text
from .edit_plan_validator import clip_frames


def cues_for(plan, analysis, fps):
    transcripts = {item["media_id"]: item["transcript"] for item in analysis["items"]}
    cues = []
    for index, clip in enumerate(plan["clips"]):
        start, end = clip["source_in"], clip["source_out"]
        position = clip["timeline_position"]
        limit = position + clip_frames(clip, fps) / fps
        if index + 1 < len(plan["clips"]):
            limit = min(limit, plan["clips"][index + 1]["timeline_position"])
        for segment in transcripts.get(clip["media_id"], []):
            if segment["end"] <= start or segment["start"] >= end:
                continue
            at = position + (max(segment["start"], start) - start) / clip["speed"]
            until = min(limit, position + (min(segment["end"], end) - start) / clip["speed"])
            text = re.sub(r"\s+", " ", segment["text"]).strip()
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if text and until - at >= 0.001:
                cues.append({"start": round(at, 3), "end": round(until, 3), "text": text})
    ordered = []
    for cue in sorted(cues, key=lambda item: item["start"]):
        if ordered:
            cue["start"] = max(cue["start"], ordered[-1]["end"])
        if cue["end"] > cue["start"]:
            ordered.append(cue)
    return ordered


def timestamp(value):
    milliseconds = round(value * 1000)
    hours, remainder = divmod(milliseconds, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, fractional = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{fractional:03d}"


def write_srt(path, cues):
    write_text(path, "\n".join(
        f"{index}\n{timestamp(cue['start'])} --> {timestamp(cue['end'])}\n{cue['text']}\n"
        for index, cue in enumerate(cues, 1)
    ))


def validate_cues(cues, duration):
    end = 0.0
    for cue in cues:
        if not end <= cue["start"] < cue["end"] <= duration + 0.001:
            return False
        end = cue["end"]
    return True
