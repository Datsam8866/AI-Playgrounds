from .common import fingerprint, read_json, write_json
from .keyframe_extractor import contact_sheet
from .moment_scorer import score


def _round_robin(groups, limit):
    selected = []
    depth = 0
    while len(selected) < limit:
        row = [group[depth] for group in groups if len(group) > depth]
        if not row:
            break
        selected.extend(row[:limit - len(selected)])
        depth += 1
    return selected


def export_packet(work, project, analysis, preferences, feedback, settings, db, media_ids=None):
    budget = settings.data["ai"]
    items = [item for item in analysis["items"] if not media_ids or item["media_id"] in media_ids]
    if not items:
        raise ValueError("No matching analyzed media for the GPT packet")
    preferred = set(preferences.get("preferred_moments", []))
    items.sort(key=lambda item: (
        item["media_id"] in preferred, item.get("annotations", {}).get("emotional_value") or 0,
        item["score"]["weighted_known"] or 0,
    ), reverse=True)
    frame_budget = budget["max_frames"]
    transcript_budget = budget["max_transcript_chars"]
    if type(frame_budget) is not int or not 1 <= frame_budget <= 200:
        raise ValueError("AI frame budget must be an integer from 1 to 200")
    if type(transcript_budget) is not int or transcript_budget < 0:
        raise ValueError("AI transcript character budget must be a nonnegative integer")
    frame_groups = [sorted(item["frames"], key=lambda frame: (
        -frame["metrics"]["blur_variance"], frame["timestamp"]
    )) for item in items]
    frames = _round_robin(frame_groups, frame_budget)
    selected_ids = {frame["media_id"] for frame in frames}
    selected = [item for item in items if item["media_id"] in selected_ids]
    remaining = transcript_budget
    clips = []
    for item in selected:
        ranges = [frame["timestamp"] for frame in frames if frame["media_id"] == item["media_id"]]
        excerpts = []
        nearby = sorted(item["transcript"], key=lambda row: (
            min(abs((row["start"] + row["end"]) / 2 - time) for time in ranges), row["start"],
        ))
        for row in nearby[:4]:
            text = row["text"][:remaining]
            if text:
                excerpts.append({**row, "text": text})
                remaining -= len(text)
        metadata = {
            key: item[key] for key in ("media_id", "kind", "duration", "creation_time", "score")
        }
        metadata["scenes"] = [
            scene for scene in item["scenes"] if any(scene["start"] <= time <= scene["end"] for time in ranges)
        ]
        clips.append({**metadata, "frame_times": ranges, "transcript_excerpts": excerpts})
    packet = {
        "project_id": project,
        "preferences": preferences, "recent_feedback": feedback,
        "frames": [{key: frame[key] for key in ("media_id", "timestamp", "metrics")} for frame in frames],
        "media": clips, "token_usage": "Unknown",
    }
    digest = fingerprint({"packet": packet, "keys": [item["cache_key"] for item in selected],
                          "budget": budget})
    target = work / "analysis" / f"gpt-{digest[:16]}"
    target.mkdir(exist_ok=True)
    packet_path = target / "packet.json"
    if not packet_path.exists():
        for index in range(0, len(frames), 16):
            contact_sheet(work, frames[index:index + 16], target / f"contact-{index // 16 + 1:02d}.jpg")
        write_json(packet_path, {**packet, "batch_digest": digest})
    db.tokens(project, digest, "Unknown")
    return target


def annotations_for(work, analysis, weights):
    path = work / "analysis" / "annotations.json"
    if not path.exists():
        return analysis
    cached = read_json(path)
    for item in analysis["items"]:
        entry = cached.get(item["media_id"])
        if entry and entry["cache_key"] == item["cache_key"]:
            item["annotations"] = entry["factors"]
            factors = item["score"]["factors"]
            item["score"] = score(weights, factors["visual_quality"], factors["audio_quality"], entry["factors"])
    return analysis
