from PIL import Image, ImageDraw, ImageOps

from .common import command
from .metadata_extractor import PHOTO_FILTERS
from .proxy_generator import color_filter
from .quality_analyzer import frame_metrics


def extract(ffmpeg, path, record, destination, work, times, width):
    frames = []
    previous = None
    for index, timestamp in enumerate(times):
        target = destination / f"{index:03d}.jpg"
        orientation = record["metadata"].get("exif_orientation")
        rotate = ["-noautorotate"] if orientation else []
        command(
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{timestamp:.6f}", *rotate, "-i", path, "-map", "0:V:0",
            "-frames:v", 1, "-filter_threads", 2, "-threads", 2,
            "-vf", f"{PHOTO_FILTERS.get(orientation, '')}{color_filter(record['metadata'])}scale={width}:-2",
            target,
        )
        if not target.is_file():
            # Very sparse or short video may have no decoded frame after the seek point.
            if times != [0.0]:
                continue
            raise ValueError("No representative frame was decoded")
        metrics, previous = frame_metrics(target, previous)
        frames.append({"timestamp": timestamp, "path": target.relative_to(work).as_posix(), "metrics": metrics})
    if not frames and times != [0.0]:
        return extract(ffmpeg, path, record, destination, work, [0.0], width)
    return frames


def contact_sheet(work, frames, output):
    columns = min(4, len(frames))
    if not columns:
        return
    width, height = 240, 164
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (width * columns, height * rows), "#202020")
    draw = ImageDraw.Draw(sheet)
    for index, frame in enumerate(frames):
        x, y = (index % columns) * width, (index // columns) * height
        with Image.open(work / frame["path"]) as source:
            tile = ImageOps.contain(source, (width - 8, height - 28))
            sheet.paste(tile, (x + (width - tile.width) // 2, y + (height - 28 - tile.height) // 2))
        label = f"{frame['media_id'][:14]}  {frame['timestamp']:.2f}s"
        draw.text((x + 8, y + height - 22), label, fill="white")
    sheet.save(output, quality=86)
