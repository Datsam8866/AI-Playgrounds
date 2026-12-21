import shutil
from pathlib import Path

import pytest
import yaml

from family_film.cli import main
from family_film.common import command, hash_file, read_json, write_json
from family_film.config import Settings
from family_film.metadata_extractor import inspect
from family_film.pipeline import Pipeline

import runpy


ROOT = Path(__file__).resolve().parents[2]
generate = runpy.run_path(str(ROOT / "08_TESTS" / "fixtures" / "generate.py"))["generate"]


@pytest.fixture
def local(tmp_path):
    checkout = Settings(ROOT)
    names = ("ffmpeg", "ffprobe")
    try:
        tools = {name: checkout.tool(name) for name in names}
    except ValueError as error:
        pytest.skip(str(error))
    shutil.copytree(ROOT / "05_CONFIG", tmp_path / "05_CONFIG")
    (tmp_path / "04_DATABASE").mkdir()
    shutil.copy(ROOT / "04_DATABASE" / "schema.sql", tmp_path / "04_DATABASE" / "schema.sql")
    shutil.copytree(ROOT / "04_DATABASE" / "migrations", tmp_path / "04_DATABASE" / "migrations")
    path = tmp_path / "05_CONFIG" / "settings.yaml"
    data = checkout.data
    data["runtime_root"] = "."
    data["tools"].update(tools)
    data["output"].update(width=320, height=180, encode_preset="ultrafast")
    data["ai"].update(max_frames=1, max_transcript_chars=5)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    generate(tools["ffmpeg"], tmp_path)
    return tmp_path, Settings(tmp_path)


def test_incremental_end_to_end(local):
    root, settings = local
    pipeline = Pipeline(settings, "integration")
    first_file = root / "01_INPUT/videos/01-pattern.mp4"
    before = hash_file(first_file)
    copy = first_file.with_name("duplicate.mov")
    shutil.copy(first_file, copy)
    copy.with_name("unsupported.txt").write_text("fixture", encoding="utf-8")
    report = pipeline.run("daily_life", 6, "bed.wav", True)
    assert report["analysis"] == {"items": 2, "cache_hits": 0, "failures": 0}
    assert report["quality"]["passed"], report["quality"]
    assert report["quality"]["duration_seconds"] == pytest.approx(6, abs=0.1)
    assert (pipeline.output / "final" / report["quality"]["film"]).is_file()
    assert sum(item["duplicate"] for item in pipeline.manifest()["records"]) == 1
    assert len(pipeline.manifest()["skipped"]) == 1
    second_draft = pipeline.render()
    assert second_draft.is_file()
    assert pipeline.validate()["passed"]
    assert hash_file(first_file) == hash_file(copy) == before
    cached = pipeline.analyze()
    assert (cached["cache_hits"], cached["new_analyses"]) == (2, 0)
    added = first_file.with_name("new-blue.mp4")
    command(settings.tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
            "color=blue:size=320x240:d=1", "-c:v", "libx264", added)
    pipeline.scan()
    incremental = pipeline.analyze()
    assert (incremental["cache_hits"], incremental["new_analyses"]) == (2, 1)
    packet = pipeline.packet(None)
    contents = read_json(packet / "packet.json")
    assert len(contents["frames"]) == 1
    assert len(contents["media"]) == 1
    assert contents["token_usage"] == "Unknown"
    assert pipeline.packet(None) == packet
    with pipeline.db.transaction() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT COUNT(*) FROM edit_plans").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM token_usage").fetchone()[0] == 1
    other = Pipeline(settings, "other")
    other.scan()
    assert other.analyze()["cache_hits"] == 0
    assert other.work != pipeline.work and other.output != pipeline.output


def test_source_change_blocks_render(local):
    root, settings = local
    pipeline = Pipeline(settings, "tamper-check")
    pipeline.scan()
    pipeline.analyze()
    pipeline.make_plan("daily_life", 5, None, False)
    with (root / "01_INPUT/videos/01-pattern.mp4").open("ab") as stream:
        stream.write(b"synthetic edit")
    with pytest.raises(ValueError, match="hashes changed"):
        pipeline.render()


def test_corrupt_draft_produces_a_failed_report(local):
    _, settings = local
    pipeline = Pipeline(settings, "quality-failure")
    pipeline.scan()
    pipeline.analyze()
    pipeline.make_plan("daily_life", 4, None, False)
    draft = pipeline.render()
    draft.write_bytes(b"synthetic broken draft")
    report = pipeline.validate()
    assert not report["passed"]
    assert not report["checks"]["decodable"]
    assert not any((pipeline.output / "final").iterdir())
    assert (pipeline.output / "reports" / report["report"]).is_file()


def test_cli_preflight_and_private_packet_gate(local):
    root, _ = local
    assert main(["--root", str(root), "check"]) == 0
    assert main(["--root", str(root), "gpt-packet"]) == 1
    assert main(["--root", str(root), "--project", "../invalid", "scan"]) == 1


@pytest.mark.parametrize("mode", ["soft", "burn"])
def test_transcript_rendering(local, mode):
    _, settings = local
    settings.data["planning"]["subtitle_mode"] = mode
    pipeline = Pipeline(settings, mode)
    pipeline.scan()
    report = pipeline.analyze()
    clip = next(item for item in report["items"] if item["kind"] == "video")
    clip["transcript"] = [{"start": 0.2, "end": 1.4, "text": "A synthetic caption"}]
    write_json(pipeline.analysis_path, report)
    pipeline.make_plan("daily_life", 5, None, False)
    pipeline.render()
    quality = pipeline.validate()
    assert quality["passed"], quality
    assert any((pipeline.work / "subtitles").glob("*.srt"))


def test_hdr_vfr_and_rotation(local):
    root, settings = local
    ffmpeg = settings.tool("ffmpeg")
    ffprobe = settings.tool("ffprobe")
    directory = root / "01_INPUT" / "videos"
    source = root / "vfr.mp4"
    command(ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2",
            "-vf", "select='not(mod(n,2))+not(mod(n,7))'", "-fps_mode", "vfr",
            "-c:v", "libx264", source)
    command(ffmpeg, "-v", "error", "-display_rotation", "90", "-i", source,
            "-c", "copy", directory / "vfr-rotated.mov")
    command(ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=2",
            "-vf", "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc",
            "-c:v", "libx265", "-x265-params", "log-level=error:pools=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
            directory / "hdr.mp4")
    pipeline = Pipeline(settings, "format-mix")
    report = pipeline.run("daily_life", 9, None, False)
    assert report["quality"]["passed"], report
    assert report["clips"] == 4
    metadata = {item["path"]: item["metadata"] for item in pipeline.manifest()["records"]}
    rotated = metadata["videos/vfr-rotated.mov"]
    assert rotated["rotation"] == 90 and rotated["fps"] != rotated["nominal_fps"]
    assert metadata["videos/hdr.mp4"]["hdr"]
    output = pipeline.output / "final" / report["quality"]["film"]
    stream = inspect(ffprobe, output)["streams"][0]
    assert stream["color_transfer"] == "bt709"
