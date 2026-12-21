import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def fingerprint(data):
    return hashlib.sha256(json_bytes(data)).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_text(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def command(executable, *args, cwd=None):
    result = subprocess.run(
        [str(executable), *map(str, args)], cwd=cwd, capture_output=True,
        encoding="utf-8", errors="replace",
    )
    if result.returncode:
        detail = "\n".join(result.stderr.strip().splitlines()[-12:])
        raise RuntimeError(f"{Path(executable).stem} exited with code {result.returncode}\n{detail}")
    return result
