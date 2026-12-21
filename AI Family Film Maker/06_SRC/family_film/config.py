import os
import re
import shutil
from pathlib import Path

import yaml


WORK_DIRS = (
    "metadata", "proxies", "keyframes", "contact_sheets", "transcripts",
    "analysis", "edit_plans", "subtitles", "temp",
)
OUTPUT_DIRS = ("drafts", "final", "reports")
LOG_DIRS = ("execution", "errors", "performance")
RUNTIME_PATHS = {"input", "workspace", "output", "database", "logs"}


def read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path.name}")
    return data


class Settings:
    def __init__(self, root, config=None):
        self.root = Path(root).resolve()
        config_path = self.resolve(config or "05_CONFIG/settings.yaml")
        self.data = read_yaml(config_path)
        runtime = os.path.expandvars(self.data.get("runtime_root", "."))
        if "${LOCALAPPDATA}" in runtime:
            raise ValueError("LOCALAPPDATA is unavailable. Set runtime_root to a local directory.")
        self.runtime_root = self.resolve(runtime)
        audio = self.data["output"]
        for field in ("width", "height", "fps", "sample_rate"):
            if type(audio[field]) is not int or audio[field] <= 0:
                raise ValueError(f"output.{field} must be a positive integer")
        if audio["width"] % 2 or audio["height"] % 2:
            raise ValueError("Output width and height must be even")
        if audio["container"] not in {"mp4", "mov", "mkv"}:
            raise ValueError("Container must be mp4, mov, or mkv")
        quality = self.data["quality"]
        if type(quality["max_retries"]) is not int or not 0 <= quality["max_retries"] <= 5:
            raise ValueError("quality.max_retries must be an integer from 0 to 5")
        for key in ("workspace", "output", "database", "logs"):
            path = self.path(key)
            source = self.path("input")
            if path.is_relative_to(source) or source.is_relative_to(path):
                raise ValueError(f"The {key} path overlaps the read-only input tree")

    def resolve(self, value):
        return (self.root / value).resolve()

    def path(self, name):
        base = self.runtime_root if name in RUNTIME_PATHS else self.root
        return (base / os.path.expandvars(self.data["paths"][name])).resolve()

    def tool(self, name):
        value = os.environ.get(f"FAMILY_FILM_{name.upper()}", self.data["tools"][name])
        found = shutil.which(value)
        if found:
            return str(Path(found).resolve())
        candidate = self.resolve(value)
        if candidate.is_file():
            return str(candidate)
        if value == name:
            paths = sorted(
                self.root.glob(f".tools/ffmpeg/*/bin/{name}.exe"), reverse=True
            )
            if paths:
                return str(paths[0].resolve())
        raise ValueError(f"{name} is unavailable. Set FAMILY_FILM_{name.upper()} or tools.{name}.")

    def preset(self, name):
        if not re.fullmatch(r"[a-z][a-z_]*", name):
            raise ValueError("Invalid preset name")
        return read_yaml(self.path("presets") / f"{name}.yaml")

    def preferences(self):
        path = self.path("preferences")
        values = read_yaml(path)
        local = path.with_name(f"{path.stem}.local{path.suffix}")
        if local.exists():
            values.update(read_yaml(local))
        return values

    def project_directory(self, area, project_id):
        base = self.path(area)
        directory = (base / project_id).resolve()
        if directory.parent != base:
            raise ValueError(f"Project {area} directory resolves outside its configured parent")
        return directory

    def prepare(self, project_id):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", project_id):
            raise ValueError("Project ID must be 1–64 lowercase letters, digits, hyphens or underscores")
        if re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", project_id):
            raise ValueError("Project ID is reserved on Windows")
        for name in ("videos", "photos", "music"):
            folder = self.path("input") / name
            if folder.resolve().parent != self.path("input"):
                raise ValueError("Input subfolder resolves outside the input tree")
            folder.mkdir(parents=True, exist_ok=True)
        for area, names in (("workspace", WORK_DIRS), ("output", OUTPUT_DIRS), ("logs", LOG_DIRS)):
            base = self.project_directory(area, project_id)
            for name in names:
                folder = base / name
                if folder.resolve().parent != base:
                    raise ValueError(f"Invalid linked project directory: {name}")
                folder.mkdir(parents=True, exist_ok=True)
