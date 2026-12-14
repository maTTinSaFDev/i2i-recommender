import csv
import json
from pathlib import Path

import duckdb
import pytest

from i2i_recommender.cli import main
from i2i_recommender.data import DataPaths, infer_training_cutoff, validate_data


def _sample(
    root: Path,
    item_id: object = "-203",
    event_time: str = "-9",
    view_time: str = "-8",
) -> DataPaths:
    paths = DataPaths.from_data_dir(root)
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE catalog AS
            SELECT ? AS item_id, 'm' AS microcat_id,
                   'l' AS location_id, 'r' AS region_id
            """,
            [item_id],
        )
        con.execute("INSERT INTO catalog VALUES ('718', 'm', 'l', 'r')")
        con.execute(
            """
            CREATE TABLE history AS
            SELECT 'buyer' AS user_id, '718' AS item_id,
                   'view' AS event_type, ? AS event_time_offset_us,
                   'm' AS microcat_id, 'l' AS location_id, 'r' AS region_id
            """,
            [event_time],
        )
        con.execute(
            """
            CREATE TABLE requests AS
            SELECT 'r_0001' AS request_id, 'buyer' AS user_id,
                   '718' AS anchor_item_id, ? AS anchor_view_offset_us
            """,
            [view_time],
        )
        for table, path in paths.as_dict().items():
            escaped = str(path).replace("'", "''")
            con.execute(f"COPY {table} TO '{escaped}' (FORMAT PARQUET)")
    return paths


@pytest.mark.parametrize("bad_time", ["not-a-time", "0.5", "1e2", str(2**63)])
def test_validation_rejects_timestamps_that_are_not_bigints(tmp_path: Path, bad_time: str) -> None:
    paths = _sample(tmp_path, event_time=bad_time, view_time=bad_time)
    report = validate_data(paths, raise_on_error=False)
    assert report["checks"]["invalid_history_timestamps"] == 1
    assert report["checks"]["invalid_request_timestamps"] == 1
    assert len(report["errors"]) == 2


@pytest.mark.parametrize("bad_id", ["", "-20 3", "a\tb", 718.0])
def test_catalog_keys_must_round_trip(tmp_path: Path, bad_id: object) -> None:
    paths = _sample(tmp_path, item_id=bad_id)
    with pytest.raises(ValueError, match="catalog"):
        validate_data(paths)


def test_positive_offsets_need_explicit_common_cutoff(tmp_path: Path, capsys) -> None:
    paths = _sample(tmp_path, event_time="10", view_time="15")
    model = tmp_path / "model.duckdb"
    args = ["fit", "--data-dir", str(tmp_path), "--model-path", str(model)]
    assert main(args) == 2
    assert "--cutoff-us" in capsys.readouterr().err
    assert not model.exists()
    with pytest.raises(ValueError, match="anchor_view_offset_us"):
        infer_training_cutoff(paths.requests, cutoff_us=14)
    assert main(args + ["--cutoff-us", "20"]) == 0
    assert json.loads(capsys.readouterr().out)["cutoff_us"] == 20


def test_run_preserves_leading_zeroes_and_shared_connection(tmp_path: Path, capsys) -> None:
    paths = _sample(tmp_path, item_id="0007", view_time="0")
    with duckdb.connect() as con:
        assert infer_training_cutoff(paths.requests, con=con) == 0
        assert con.execute("SELECT 1").fetchone() == (1,)
    answer = tmp_path / "answer.csv"
    code = main([
        "run", "--data-dir", str(tmp_path),
        "--model-path", str(tmp_path / "model.duckdb"),
        "--output", str(answer),
    ])
    assert code == 0, capsys.readouterr().err
    with answer.open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [["request_id", "item_ids"], ["r_0001", "0007"]]


@pytest.mark.parametrize("name", ["catalog.parquet", "history.parquet", "requests.parquet", "model.duckdb"])
def test_run_rejects_unsafe_output_before_training(tmp_path: Path, name: str, capsys) -> None:
    paths = _sample(tmp_path)
    model = tmp_path / "model.duckdb"
    before = [p.read_bytes() for p in paths.as_dict().values()]
    code = main([
        "run", "--data-dir", str(tmp_path),
        "--model-path", str(model),
        "--output", str(tmp_path / name),
    ])
    assert code == 2
    assert "совпадает" in capsys.readouterr().err
    assert not model.exists()
    assert [p.read_bytes() for p in paths.as_dict().values()] == before


def test_history_validation_needs_no_final_catalog(tmp_path: Path) -> None:
    sample_dir = tmp_path / "source"
    sample_dir.mkdir()
    sample = _sample(sample_dir)
    paths = DataPaths(tmp_path / "missing_catalog", sample.history, tmp_path / "missing_requests")
    report = validate_data(paths, history_only=True)
    assert set(report["files"]) == {"history"}
    assert report["checks"]["history_time_max_us"] == -9
