from pathlib import Path
from tempfile import TemporaryDirectory

from .audio_mixer import mix_filter
from .common import command
from .media_scanner import source_path
from .proxy_generator import SDR_TAGS
from .subtitle_generator import validate_cues, write_srt
from .video_editor import join_timeline, normalize_clip


def render(ffmpeg, settings, work, target, plan, records, cues, retry=False):
    output = settings.data["output"]
    input_root = settings.path("input")
    duration = plan["expected_duration"]
    if not validate_cues(cues, duration):
        raise ValueError("Subtitle timestamps overlap or extend beyond the film")
    with TemporaryDirectory(dir=work / "temp", prefix="render-") as directory:
        job = Path(directory)
        for index, clip in enumerate(plan["clips"], 1):
            record = records[clip["media_id"]]
            normalize_clip(ffmpeg, source_path(input_root, record), record, clip, output,
                           job / f"clip-{index:04d}.mkv")
        timeline = join_timeline(ffmpeg, job, plan["clips"], output)
        args = ["-i", timeline.name]
        if plan["music"]:
            music = source_path(input_root, records[plan["music"]["media_id"]])
            args += ["-stream_loop", -1, "-i", music]
        mode = plan["subtitles"]["mode"]
        soft = bool(cues) and mode == "soft"
        burn = bool(cues) and mode == "burn"
        if soft or burn:
            write_srt(job / "captions.srt", cues)
        maps = ["-map", "0:v:0", "-map", "[mixed]"]
        if soft:
            args += ["-i", "captions.srt"]
            codec = "srt" if output["container"] == "mkv" else "mov_text"
            maps += ["-map", f"{2 if plan['music'] else 1}:s:0", "-c:s", codec]
        filters = f"fps={output['fps']},format=yuv420p,{SDR_TAGS}"
        if burn:
            filters += ",subtitles=captions.srt"
        mux = ["-movflags", "+faststart"] if output["container"] in {"mp4", "mov"} else []
        quality = ["-crf", output["crf"], "-preset", output["encode_preset"]] if (
            output["video_codec"] in {"libx264", "libx265"}
        ) else []
        command(
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args,
            "-filter_threads", 2, "-filter_complex_threads", 2,
            "-filter_complex", mix_filter(plan, output["sample_rate"], plan["music"], retry),
            *maps, "-vf", filters, "-t", f"{duration:.8f}",
            "-c:v", output["video_codec"], "-threads", 2, *quality,
            "-color_primaries", "bt709", "-colorspace", "bt709", "-color_trc", "bt709",
            "-c:a", output["audio_codec"], "-ar", output["sample_rate"], "-ac", 2,
            "-map_metadata", "-1", "-map_chapters", "-1", *mux, target,
            cwd=job,
        )
