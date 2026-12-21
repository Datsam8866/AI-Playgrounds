import json
from fractions import Fraction
from datetime import datetime

from PIL import Image

from .common import command


def inspect(ffprobe, path):
    result = command(ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path)
    return json.loads(result.stdout)


def seconds(value, default=0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fps(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def photo_tags(path):
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            original = exif.get_ifd(34665).get(36867) or exif.get(306)
            orientation = exif.get(274)
    except (OSError, ValueError, SyntaxError):
        return None, None
    try:
        date = datetime.strptime(original, "%Y:%m:%d %H:%M:%S").isoformat()
    except (TypeError, ValueError):
        date = None
    return date, orientation if type(orientation) is int and 1 <= orientation <= 8 else None


PHOTO_FILTERS = {
    2: "hflip,", 3: "hflip,vflip,", 4: "vflip,", 5: "transpose=clock,hflip,",
    6: "transpose=clock,", 7: "transpose=clock,vflip,", 8: "transpose=cclock,",
}


def metadata(ffprobe, ffmpeg, path, kind):
    raw = inspect(ffprobe, path)
    video = next((s for s in raw.get("streams", []) if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), {})
    audio = next((s for s in raw.get("streams", []) if s["codec_type"] == "audio"), {})
    fmt = raw.get("format", {})
    if (kind in {"video", "photo"} and not video) or (kind == "music" and not audio):
        raise ValueError("A required media stream is missing")
    duration = seconds((video if kind == "video" else audio).get("duration"), seconds(fmt.get("duration")))
    if kind != "photo" and duration <= 0:
        raise ValueError("Media has no usable duration")
    if kind == "photo":
        duration = None
    matrix = next((item for item in video.get("side_data_list", []) if "rotation" in item), {})
    tags = {**fmt.get("tags", {}), **video.get("tags", {})}
    captured, orientation = photo_tags(path) if kind == "photo" else (None, None)
    transfer = video.get("color_transfer")
    hdr = transfer in {"smpte2084", "arib-std-b67"}
    source_codec = video.get("codec_name")
    compatibility = []
    if source_codec == "hevc" or path.suffix.lower() in {".heic", ".heif"} or hdr:
        command(ffmpeg, "-v", "error", "-xerror", "-i", path, "-map", "0:V:0", "-frames:v", 1, "-f", "null", "-")
        compatibility.append("FFmpeg decoded a representative frame")
    if hdr:
        compatibility.append("HDR requires zscale and tonemap for SDR export")
    return {
        "duration": duration, "container_duration": seconds(fmt.get("duration")),
        "width": video.get("width"), "height": video.get("height"),
        "fps": fps(video.get("avg_frame_rate")), "nominal_fps": fps(video.get("r_frame_rate")),
        "creation_time": captured or tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time"),
        "rotation": matrix.get("rotation", seconds(tags.get("rotate"))),
        "exif_orientation": orientation,
        "video_codec": source_codec, "hdr": hdr, "color_transfer": transfer,
        "color_primaries": video.get("color_primaries"), "color_space": video.get("color_space"),
        "audio": {
            "codec": audio.get("codec_name"), "sample_rate": audio.get("sample_rate"),
            "channels": audio.get("channels"),
        } if audio else None,
        "compatibility": compatibility,
    }
