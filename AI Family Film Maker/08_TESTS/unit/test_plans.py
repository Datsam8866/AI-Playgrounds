from copy import deepcopy
from pathlib import Path

import pytest

from family_film.config import Settings, read_yaml
from family_film.edit_plan_validator import validate_plan
from family_film.moment_scorer import score
from family_film.scene_detector import sample_times
from family_film.story_planner import make_plan
from family_film.subtitle_generator import cues_for, validate_cues


ROOT = Path(__file__).resolve().parents[2]
A, B = "a" * 64, "b" * 64


def inputs():
    settings = Settings(ROOT)
    weights = read_yaml(settings.path("weights"))
    evaluation = score(weights, 0.7, None)
    analysis = {
        "items": [
            {"media_id": A, "kind": "video", "scenes": [{"start": 0, "end": 6}],
             "mtime_ns": 1, "score": evaluation, "transcript": [{"start": 0, "end": 2, "text": "Scene one"}]},
            {"media_id": B, "kind": "photo", "scenes": [], "mtime_ns": 2,
             "score": evaluation, "transcript": []},
        ],
    }
    manifest = {"records": [
        {"media_id": A, "kind": "video", "metadata": {"duration": 6}},
        {"media_id": B, "kind": "photo", "metadata": {"duration": None}},
    ]}
    return settings, weights, analysis, manifest


def test_semantics_stay_unknown():
    settings = Settings(ROOT)
    weights = read_yaml(settings.path("weights"))
    result = score(weights, 0.1, 0.4)
    assert result["unknown"] == ["emotional_value", "family_interaction", "event_uniqueness"]
    assert result["weight_covered"] == 0.2
    assert score(weights, 0.1, 0.4, {"emotional_value": 1})["weighted_known"] > result["weighted_known"]


def test_schema_and_timestamps():
    settings, weights, analysis, manifest = inputs()
    plan = make_plan("demo", "daily_life", settings.preset("daily_life"), analysis,
                     settings.data, weights, {}, 8)
    assert validate_plan(plan, manifest, settings, "demo")
    assert plan["expected_duration"] == 8
    assert plan["clips"][1]["transition"]["type"] == "crossfade"
    bad = deepcopy(plan)
    bad["clips"][0]["source_out"] = 7
    with pytest.raises(ValueError, match="exceeds"):
        validate_plan(bad, manifest, settings, "demo")
    bad = deepcopy(plan)
    bad["clips"][1]["timeline_position"] += 1
    with pytest.raises(ValueError, match="timeline"):
        validate_plan(bad, manifest, settings, "demo")
    bad = deepcopy(plan)
    bad["clips"][0].pop("crop")
    with pytest.raises(ValueError, match="schema"):
        validate_plan(bad, manifest, settings, "demo")
    with pytest.raises(ValueError, match="another project"):
        validate_plan(plan, manifest, settings, "other")


def test_subtitles_map_to_timeline():
    settings, weights, analysis, _ = inputs()
    plan = make_plan("demo", "daily_life", settings.preset("daily_life"), analysis,
                     settings.data, weights, {}, 8)
    cues = cues_for(plan, analysis, 30)
    assert cues == [{"start": 0.0, "end": 2.0, "text": "Scene one"}]
    assert validate_cues(cues, 8)
    assert not validate_cues([{"start": 1, "end": 9}], 8)


def test_sparse_frames_are_bounded_and_sorted():
    scenes = [{"start": start, "end": start + 4} for start in range(0, 80, 4)]
    times = sample_times(scenes, 80, 5, 6)
    assert len(times) == 5
    assert times == sorted(set(times))
    assert all(0 <= time < 80 for time in times)
