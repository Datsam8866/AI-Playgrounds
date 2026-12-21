from statistics import mean

from PIL import Image, ImageChops, ImageFilter, ImageStat


def frame_metrics(path, previous):
    with Image.open(path) as image:
        gray = image.convert("L").resize((160, 90))
    motion = ImageStat.Stat(ImageChops.difference(gray, previous)).mean[0] if previous else None
    try:
        import cv2
        import numpy
    except ImportError:
        blur = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES).crop((1, 1, 159, 89))).var[0]
    else:
        blur = cv2.Laplacian(numpy.asarray(gray), cv2.CV_64F).var()
    return {
        "blur_variance": round(float(blur), 3),
        "brightness": round(ImageStat.Stat(gray).mean[0], 3),
        "motion_difference": round(motion, 3) if motion is not None else None,
    }, gray


def visual_score(frames):
    if not frames:
        return None
    scores = []
    for frame in frames:
        bright = frame["metrics"]["brightness"]
        detail = frame["metrics"]["blur_variance"]
        exposure = max(0, 1 - abs(bright - 128) / 128)
        scores.append(0.6 * exposure + 0.4 * min(1, detail / 200))
    return round(mean(scores), 3)
