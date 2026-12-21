"""Generate non-personal photo, video and audio for local tests."""

from family_film.common import command


def generate(ffmpeg, root, *, name="01-pattern", frequency=520):
    input_root = root / "01_INPUT"
    for folder in ("videos", "photos", "music"):
        (input_root / folder).mkdir(parents=True, exist_ok=True)
    base = ("-hide_banner", "-loglevel", "error", "-nostdin", "-y")
    command(ffmpeg, *base,
            "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=4",
            "-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=48000:duration=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-threads", 2,
            input_root / "videos" / f"{name}.mp4")
    command(ffmpeg, *base, "-f", "lavfi", "-i", "testsrc=s=240x320:r=1",
            "-frames:v", 1, "-threads", 1, input_root / "photos" / "02-poster.png")
    command(ffmpeg, *base, "-f", "lavfi", "-i", "sine=frequency=190:sample_rate=48000:duration=2",
            "-c:a", "pcm_s16le", input_root / "music" / "bed.wav")
