from .common import command, fingerprint, hash_file, write_json
from .metadata_extractor import metadata


EXTENSIONS = {
    "videos": {"video": {".mp4", ".mov", ".m4v"}},
    "photos": {"photo": {".jpg", ".jpeg", ".png", ".heic", ".heif"}},
    "music": {"music": {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}},
}


def source_path(input_root, record):
    path = input_root / record["path"]
    resolved = path.resolve()
    if path.is_symlink() or resolved != path or not resolved.is_relative_to(input_root):
        raise ValueError(f"Unsafe media path for {record['media_id']}")
    return resolved


def verify_sources(input_root, manifest):
    changed = []
    for record in manifest["records"]:
        try:
            path = source_path(input_root, record)
            if hash_file(path) != record["sha256"]:
                changed.append(record["media_id"])
        except (ValueError, OSError):
            changed.append(record["media_id"])
    return sorted(set(changed))


def scan(settings, db, project, work, ffmpeg, ffprobe):
    version = fingerprint({
        "ffprobe": command(ffprobe, "-version").stdout.splitlines()[0],
        "ffmpeg": command(ffmpeg, "-version").stdout.splitlines()[0],
        "metadata": 2,
    })
    root = settings.path("input")
    records, skipped, seen = [], [], {}
    for folder, supported in EXTENSIONS.items():
        for path in sorted((root / folder).rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or path.resolve() != path:
                skipped.append({"path": relative, "reason": "Linked paths are excluded"})
                continue
            if not path.is_file():
                continue
            kind = next((kind for kind, suffixes in supported.items()
                         if path.suffix.lower() in suffixes), None)
            if kind is None:
                skipped.append({"path": relative, "reason": "Unsupported format for this folder"})
                continue
            try:
                before = path.stat()
                sha256 = hash_file(path)
                media_id = sha256
                data = seen.get(media_id) or db.media_metadata(media_id, version)
                if data is None:
                    data = metadata(ffprobe, ffmpeg, path, kind)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError("Source changed while scanning")
            except (OSError, RuntimeError, ValueError) as error:
                summary = str(error).replace(str(path), "<source>").splitlines()[0]
                skipped.append({"path": relative, "reason": summary})
                continue
            records.append({
                "media_id": media_id, "sha256": sha256, "path": relative, "kind": kind,
                "metadata": data, "duplicate": media_id in seen,
                "mtime_ns": before.st_mtime_ns,
            })
            seen[media_id] = data
    db.save_scan(project, records, version)
    manifest = {"project_id": project, "records": records, "skipped": skipped}
    write_json(work / "metadata" / "manifest.json", manifest)
    return manifest


def unique_records(manifest):
    return {record["media_id"]: record for record in reversed(manifest["records"])}
