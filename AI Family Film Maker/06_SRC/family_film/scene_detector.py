from .common import command
import re


def detect(proxy, duration, ffmpeg, config):
    try:
        from scenedetect import detect as run_detection
        from scenedetect.detectors import ContentDetector
    except ImportError:
        result = command(
            ffmpeg, "-hide_banner", "-i", proxy, "-vf",
            f"select='gt(scene,{config['scene_threshold'] / 100:.4f})',showinfo",
            "-an", "-f", "null", "-",
        )
        cuts = [float(value) for value in re.findall(r"pts_time:([\d.]+)", result.stderr)]
        method = "ffmpeg"
    else:
        scenes = run_detection(proxy.as_posix(), ContentDetector(
            threshold=config["scene_threshold"],
            min_scene_len=max(1, round(config["min_scene_seconds"] * 12)),
        ))
        cuts = [start.get_seconds() for start, _ in scenes]
        method = "pyscenedetect"
    points = [0.0]
    for cut in cuts:
        if cut - points[-1] >= config["min_scene_seconds"] and cut < duration:
            points.append(round(cut, 4))
    points.append(duration)
    return [{"start": start, "end": end} for start, end in zip(points, points[1:])], method


def sample_times(scenes, duration, maximum, interval):
    if not maximum > 0 or not interval > 0:
        raise ValueError("Keyframe limit and sampling interval must be positive")
    if not duration:
        return [0.0]
    candidates = {(scene["start"] + scene["end"]) / 2 for scene in scenes}
    count = min(maximum, max(1, int(duration / interval)))
    candidates.update((index + 0.5) * duration / count for index in range(count))
    ordered = sorted(round(min(t, max(0, duration - 0.04)), 3) for t in candidates)
    ordered = list(dict.fromkeys(ordered))
    if len(ordered) > maximum:
        ordered = [ordered[int((index + 0.5) * len(ordered) / maximum)] for index in range(maximum)]
    return ordered
