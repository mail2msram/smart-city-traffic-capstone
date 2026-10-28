"""Quick checks for the pipeline, features and CLI. Run: python -m pytest part2_python/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli_app"))

import feature_engineering as fe  # noqa: E402
import pipeline  # noqa: E402
import traffic_cli  # noqa: E402


def make_raw(rows):
    cols = pipeline.EXPECTED_COLUMNS
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def raw():
    return make_raw([
        ["New Years Day", 265.0, 0.0, 0.0, 40, "Clear", "Sky is Clear", "2017-01-02 00:00:00", 900],
        ["None", 0.0, 0.0, 0.0, 40, "Clear", "sky is clear", "2017-01-02 01:00:00", 500],
        ["None", 266.0, 9831.3, 0.0, 90, "Snow", "light snow", "2017-01-02 02:00:00", 400],
        ["None", 266.0, 0.0, 0.0, 90, "Mist", "mist", "2017-01-02 02:00:00", 400],
        ["None", 266.0, 0.0, 0.0, 90, "Mist", "mist", "2017-01-02 02:00:00", 400],
        ["None", 267.0, 0.0, 0.0, 75, " clouds ", "broken clouds", "2017-01-02 03:00:00", 6000],
    ])


def test_missing_column_fails_schema(raw):
    with pytest.raises(pipeline.PipelineError):
        pipeline.validate_schema(raw.drop(columns="temp"))


def test_missing_file_raises_pipeline_error(tmp_path):
    with pytest.raises(pipeline.PipelineError):
        pipeline.load_raw(tmp_path / "missing.csv")


def test_clean_fixes_known_issues(raw):
    out = pipeline.clean(pipeline.validate_schema(raw))
    assert out["date_time"].is_unique                     # duplicates collapsed
    assert len(out) == 4
    assert out.loc[out["date_time"] == "2017-01-02 02:00", "weather_main"].item() == "Snow"  # most severe kept
    assert out["temp"].min() > 0                           # 0 K imputed
    assert out["rain_1h"].max() < pipeline.RAIN_MAX_MM     # impossible rain imputed
    assert (out["holiday"] == "New Years Day").all()       # holiday spread to whole day
    assert set(out["weather_main"]) <= set(fe.WEATHER_SEVERITY)
    assert out["weather_description"].str.islower().all()


def test_features_and_quartile_target(raw):
    feats = fe.build_features(pipeline.clean(pipeline.validate_schema(raw)))
    assert {"hour_sin", "hour_cos", "is_weekend", "temp_c_z", "congestion_category"} <= set(feats.columns)
    assert np.allclose(feats["hour_sin"] ** 2 + feats["hour_cos"] ** 2, 1)
    assert feats.loc[feats["traffic_volume"].idxmax(), "congestion_category"] == "Severe"
    assert feats.loc[feats["traffic_volume"].idxmin(), "congestion_category"] == "Low"


def test_cli_rejects_malformed_date():
    with pytest.raises(traffic_cli.UserInputError):
        traffic_cli.parse_datetime("2017-13-45")
