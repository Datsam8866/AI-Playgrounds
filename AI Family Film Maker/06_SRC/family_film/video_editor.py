from .common import command, write_text
from .edit_plan_validator import clip_frames
from .metadata_extractor import PHOTO_FILTERS
from .proxy_generator import SDR_TAGS, color_filter


def fit_filter(width, height, crop):
    # Reset sample aspect ratio before fitting anamorphic or rotated sources.
    base = "scale=trunc(iw*sar/2)*2:ih,setsar=1,"
    if crop == "fill":
        return base + (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,"
            f"crop={width}:{height}"
        )
    return base + (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )


def normalize_clip(ffmpeg, source, record, clip, output, target):
    fps = output["fps"]
    width, height = output["width"], output["height"]
    sample_rate = output["sample_rate"]
    frames = clip_frames(clip, fps)
    duration = frames / fps
    photo = record["kind"] == "photo"
    source_length = clip["source_out"] - clip["source_in"]
    before = [] if photo else ["-ss", clip["source_in"]]
    orientation = record["metadata"].get("exif_orientation")
    if orientation:
        before += ["-noautorotate"]
    args = [*before, "-i", source]
    original = bool(record["metadata"]["audio"]) and not photo
    if not original:
        args += ["-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=stereo"]
    still = f"loop=loop=-1:size=1:start=0,setpts=N/({fps}*TB)," if photo else ""
    video = (
        f"[0:V:0]{still}trim=duration={source_length:.8f},setpts=(PTS-STARTPTS)/{clip['speed']},"
        f"{PHOTO_FILTERS.get(orientation, '')}{color_filter(record['metadata'])}"
        f"{fit_filter(width, height, clip['crop'])},"
        f"fps={fps},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,{SDR_TAGS},"
        f"setsar=1,tpad=stop_mode=clone:stop_duration={duration:.8f},"
        f"trim=end_frame={frames},setpts=PTS-STARTPTS"
    )
    audio_index = 0 if original else 1
    audio = (
        f"[{audio_index}:a:0]atrim=duration={source_length:.8f},"
        f"aresample={sample_rate}:async=1:first_pts=0,atempo={clip['speed']},"
        f"aformat=sample_rates={sample_rate}:channel_layouts=stereo,"
        f"volume={clip['original_audio_volume']},apad,atrim=duration={duration:.8f}"
    )
    if clip["transition"]["type"] == "fade":
        length = clip["transition"]["duration"]
        start = duration - length
        video += f",fade=t=in:d={length:.8f},fade=t=out:st={start:.8f}:d={length:.8f}"
        audio += f",afade=t=in:d={length:.8f},afade=t=out:st={start:.8f}:d={length:.8f}"
    command(
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args,
        "-filter_complex_threads", 2, "-filter_complex", f"{video}[v];{audio}[a]",
        "-map", "[v]", "-map", "[a]", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
        "-c:v", "libx264", "-threads", 2, "-preset", "ultrafast", "-crf", 16,
        "-color_primaries", "bt709", "-colorspace", "bt709", "-color_trc", "bt709",
        "-c:a", "pcm_s16le", target,
    )


def join_timeline(ffmpeg, job, clips, output):
    if len(clips) == 1:
        return job / "clip-0001.mkv"
    if all(clip["transition"]["type"] != "crossfade" for clip in clips):
        write_text(job / "concat.txt", "".join(
            f"file clip-{index:04d}.mkv\nduration {clip_frames(clip, output['fps']) / output['fps']:.9f}\n"
            for index, clip in enumerate(clips, 1)
        ))
        command(
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "concat", "-safe", "1", "-i", "concat.txt", "-c", "copy", "timeline.mkv",
            cwd=job,
        )
        return job / "timeline.mkv"
    fps = output["fps"]
    filters, inputs = [], []
    for index in range(len(clips)):
        inputs.extend(["-i", f"clip-{index + 1:04d}.mkv"])
        filters.extend([
            f"[{index}:v]settb=1/{fps},setpts=N[v{index}]",
            f"[{index}:a]asetpts=PTS-STARTPTS[a{index}]",
        ])
    v, a = "v0", "a0"
    for index, clip in enumerate(clips[1:], 1):
        out_v, out_a = f"mixv{index}", f"mixa{index}"
        if clip["transition"]["type"] == "crossfade":
            duration = clip["transition"]["duration"]
            offset = clip["timeline_position"]
            filters.extend([
                f"[{v}][v{index}]xfade=transition=fade:duration={duration:.8f}:offset={offset:.8f}[{out_v}]",
                f"[{a}][a{index}]acrossfade=d={duration:.8f}:c1=tri:c2=tri[{out_a}]",
            ])
        else:
            filters.extend([
                f"[{v}][v{index}]concat=n=2:v=1:a=0,settb=1/{fps},setpts=N[{out_v}]",
                f"[{a}][a{index}]concat=n=2:v=0:a=1[{out_a}]",
            ])
        v, a = out_v, out_a
    write_text(job / "timeline.txt", ";\n".join(filters))
    command(
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        *inputs, "-filter_complex_threads", 2, "-/filter_complex", "timeline.txt",
        "-map", f"[{v}]", "-map", f"[{a}]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-threads", 2, "-preset", "ultrafast", "-crf", 16, "-c:a", "pcm_s16le", "timeline.mkv",
        cwd=job,
    )
    return job / "timeline.mkv"
