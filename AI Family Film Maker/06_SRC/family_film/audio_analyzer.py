import re

from .common import command


def inspect_audio(ffmpeg, source, duration, config):
    result = command(
        ffmpeg, "-hide_banner", "-nostdin", "-i", source, "-vn",
        "-af", f"silencedetect=n={config['silence_db']}dB:d={config['silence_seconds']},volumedetect",
        "-f", "null", "-",
    )
    silences = []
    start = None
    for kind, value in re.findall(r"silence_(start|end):\s*(-?[\d.]+)", result.stderr):
        value = max(0.0, min(float(value), duration))
        if kind == "start":
            start = value
        elif start is not None:
            silences.append({"start": start, "end": value})
            start = None
    if start is not None:
        silences.append({"start": start, "end": duration})
    cursor = 0.0
    activity = []
    for gap in silences:
        if gap["start"] > cursor:
            activity.append({"start": cursor, "end": gap["start"]})
        cursor = gap["end"]
    if cursor < duration:
        activity.append({"start": cursor, "end": duration})
    peak = re.search(r"max_volume:\s*(-?[\d.]+)", result.stderr)
    peak_db = float(peak[1]) if peak else None
    active_seconds = sum(item["end"] - item["start"] for item in activity)
    score = None if peak_db is None or not active_seconds else round(min(1, max(0, 1 + peak_db / 50)), 3)
    return {"silences": silences, "activity": activity, "peak_db": peak_db, "score": score}
