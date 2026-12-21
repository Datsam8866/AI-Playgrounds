from .moment_scorer import score


STRUCTURE = ["opening", "development", "highlight", "ending"]


def candidates(analysis, preferences, weights, max_clip, photo_seconds):
    preferred = set(preferences.get("preferred_moments", []))
    items = []
    for item in analysis["items"]:
        if item["kind"] == "music":
            continue
        media_id = item["media_id"]
        evaluation = score(weights, item["score"]["factors"]["visual_quality"],
                           item["score"]["factors"]["audio_quality"], item.get("annotations"))
        rank = evaluation["weighted_known"] or 0
        known_semantics = any(value is not None for value in item.get("annotations", {}).values())
        # Technical quality only breaks ties when story value is unknown.
        priority = (media_id in preferred, known_semantics, rank)
        intervals = item["scenes"] if item["kind"] == "video" else [{"start": 0, "end": photo_seconds}]
        for scene in intervals:
            start, end = scene["start"], scene["end"]
            # Split long continuous scenes into non-overlapping usable moments.
            while start < end - 0.04:
                stop = min(end, start + max_clip)
                items.append({
                    "media_id": media_id, "source_in": start, "source_out": stop,
                    "date": item.get("creation_time") or "", "mtime_ns": item["mtime_ns"],
                    "priority": priority, "is_photo": item["kind"] == "photo",
                    "reason": ("User-preferred moment" if media_id in preferred else
                               "Ranked using supplied moment annotations" if known_semantics else
                               "Chronological candidate with local technical measurements; story value Unknown"),
                })
                start = stop
    return items


def make_plan(project, preset_name, preset, analysis, settings, weights, preferences,
              target=None, music=None):
    config = settings["planning"]
    fps = settings["output"]["fps"]
    if target is None:
        target = preset["target_seconds"]
    if isinstance(target, bool) or not 0 < target <= 3600:
        raise ValueError("Target duration must be between 0 and 3600 seconds")
    max_clip = config["max_clip_seconds"]
    photo_seconds = config["photo_seconds"]
    if not 0.05 <= max_clip <= 600 or not 0.05 <= photo_seconds <= 600:
        raise ValueError("Configured photo and clip durations must be between 0.05 and 600 seconds")
    options = candidates(analysis, preferences, weights, max_clip, photo_seconds)
    # Select diverse sources first, then fill with additional non-overlapping ranges.
    options.sort(key=lambda item: (
        item["priority"], -(item["source_in"]), item["date"], item["mtime_ns"],
    ), reverse=True)
    featured = {}
    for item in options:
        featured.setdefault(item["media_id"], item)
    pool = list(featured.values()) + [item for item in options if item is not featured[item["media_id"]]]
    selected = []
    total_frames = 0
    target_frames = max(1, round(target * fps))
    fade_frames = round(config["crossfade_seconds"] * fps)
    for item in pool:
        raw_frames = round((item["source_out"] - item["source_in"]) * fps)
        if raw_frames < 1:
            continue
        if total_frames >= target_frames:
            break
        cross_frames = min(fade_frames, raw_frames // 3, selected[-1]["frames"] // 3) if selected else 0
        frames = min(raw_frames, target_frames - total_frames + cross_frames)
        if frames <= cross_frames:
            continue
        selected.append({**item, "frames": frames})
        total_frames += frames - cross_frames
    if not selected:
        raise ValueError("No usable photo or video candidates. Analyze the project first.")
    selected.sort(key=lambda item: (item["date"], item["mtime_ns"], item["media_id"], item["source_in"]))
    if len(selected) >= 4:
        brightest = max(range(1, len(selected) - 1), key=lambda index: selected[index]["priority"])
        selected.insert(len(selected) - 1, selected.pop(brightest))
    clips = []
    position = 0
    count = len(selected)
    for index, item in enumerate(selected):
        frames = item["frames"]
        overlap = min(fade_frames, frames // 3, selected[index - 1]["frames"] // 3) if index else 0
        position -= overlap
        remaining = target_frames - position
        frames = min(remaining, frames)
        if frames <= overlap:
            break
        transition = {"type": "crossfade" if overlap else "cut", "duration": overlap / fps}
        if index == 0:
            chapter = "opening"
        elif index == count - 1:
            chapter = "ending"
        elif index == count - 2:
            chapter = "highlight"
        else:
            chapter = "development"
        clips.append({
            "order": index + 1, "chapter": chapter, "media_id": item["media_id"],
            "source_in": item["source_in"], "source_out": min(
                item["source_out"], item["source_in"] + frames / fps,
            ),
            "timeline_position": position / fps, "transition": transition,
            "speed": 1, "crop": "fit",
            "original_audio_volume": config["original_volume"] if preferences.get("preserve_original_audio", True) else 0,
            "background_music_volume": config["music_volume"] if music else 0,
            "selection_reason": item["reason"],
        })
        position += frames
    return {
        "schema_version": 1, "project_id": project, "preset": preset_name,
        "style": preset["style"], "target_duration": target, "expected_duration": position / fps,
        "structure": STRUCTURE, "music": music, "subtitles": {"mode": config["subtitle_mode"]},
        "clips": clips,
    }
