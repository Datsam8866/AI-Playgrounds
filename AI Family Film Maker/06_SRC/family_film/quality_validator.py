import re

from .common import command
from .metadata_extractor import fps, inspect, seconds
from .subtitle_generator import validate_cues


CODECS = {"libx264": "h264", "libx265": "hevc", "libopus": "opus", "libmp3lame": "mp3"}


def review(ffmpeg, ffprobe, output_path, plan, settings, cues, changed, *, continuity):
    quality = settings["quality"]
    output = settings["output"]
    try:
        probe = inspect(ffprobe, output_path)
    except (RuntimeError, OSError, ValueError):
        probe = {}
    streams = probe.get("streams", [])
    video = next((stream for stream in streams if stream["codec_type"] == "video"), {})
    audio = next((stream for stream in streams if stream["codec_type"] == "audio"), {})
    expected = plan["expected_duration"]
    duration = seconds(probe.get("format", {}).get("duration"))
    video_duration = seconds(video.get("duration"), duration)
    audio_duration = seconds(audio.get("duration"), duration)
    tolerance = max(quality["duration_tolerance"], 2 / output["fps"])
    actual_fps = fps(video.get("avg_frame_rate"))
    checks = {
        "sources_unchanged": not changed,
        "decodable": False,
        "resolution": (video.get("width"), video.get("height")) == (output["width"], output["height"]),
        "aspect_ratio": video.get("sample_aspect_ratio") == "1:1",
        "fps": actual_fps is not None and abs(actual_fps - output["fps"]) < 0.1,
        "duration": abs(duration - expected) <= tolerance and abs(video_duration - expected) <= tolerance,
        "video_codec": video.get("codec_name") == CODECS.get(output["video_codec"], output["video_codec"]),
        "sdr_color_tags": all(video.get(key) == "bt709" for key in (
            "color_space", "color_primaries", "color_transfer",
        )),
        "audio_format": audio.get("codec_name") == CODECS.get(output["audio_codec"], output["audio_codec"])
        and audio.get("sample_rate") == str(output["sample_rate"]) and audio.get("channels") == 2,
        "av_duration": bool(video and audio) and abs(video_duration - audio_duration) <= tolerance,
        "subtitle_timestamps": validate_cues(cues, expected),
        "subtitle_stream": not (cues and plan["subtitles"]["mode"] == "soft") or any(
            stream["codec_type"] == "subtitle" for stream in streams
        ),
        "no_unexpected_black": False,
        "no_clipping": False,
        "plan_continuity": continuity,
    }
    report = {
        "checks": checks, "duration_seconds": duration, "expected_duration_seconds": expected,
        "requested_duration_seconds": plan["target_duration"], "actual_fps": actual_fps,
        "target_shortfall_seconds": max(0, round(plan["target_duration"] - expected, 3)),
        "changed_source_ids": changed, "story_review": "Pending human or approved AI review",
        "video_duration": video_duration, "audio_duration": audio_duration,
    }
    if audio and video:
        try:
            decoded = command(
                ffmpeg, "-hide_banner", "-nostdin", "-xerror", "-i", output_path,
                "-map", "0:v:0", "-map", "0:a:0",
                "-vf", f"blackdetect=d={quality['black_seconds']}:pix_th=0.10",
                "-af", "volumedetect", "-f", "null", "-",
            )
        except RuntimeError:
            report["decode_error"] = "FFmpeg could not fully decode the output"
        else:
            checks["decodable"] = True
            black = [
                {"start": float(start), "end": float(end)}
                for start, end in re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)", decoded.stderr)
            ]
            peak = re.search(r"max_volume:\s*(-?[\d.]+)", decoded.stderr)
            peak_db = float(peak[1]) if peak else None
            checks["no_unexpected_black"] = not black
            checks["no_clipping"] = peak_db is not None and peak_db < quality["clip_peak_db"]
            report.update(black_intervals=black, peak_db=peak_db)
    report["passed"] = all(checks.values())
    return report
