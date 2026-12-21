from importlib import metadata

from .common import fingerprint, hash_file


ANALYSIS_VERSION = "2"


def dependency_versions():
    versions = {}
    for name in ("opencv-python-headless", "scenedetect", "faster-whisper", "ctranslate2", "Pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def model_version(path):
    if not path.is_dir():
        raise ValueError("Whisper model is not installed locally. Set paths.model to the downloaded model.")
    files = sorted(item for item in path.iterdir() if item.is_file())
    if not (path / "model.bin").is_file():
        raise ValueError("Whisper model.bin is missing")
    return {item.name: hash_file(item) for item in files}


def analysis_key(record, config, tools, model):
    return fingerprint({
        "version": ANALYSIS_VERSION, "source": record["sha256"], "kind": record["kind"],
        "config": config, "tools": tools, "model": model,
    })


def cache_complete(data, work):
    return data is not None and all(
        (work / frame["path"]).is_file() for frame in data["frames"]
    )
