import os
import subprocess
import sys
from pathlib import Path

import duckdb

from i2i_recommender.config import DAY_US, HOUR_US
from i2i_recommender.data import DataPaths, validate_data

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_data.py"


def _run(folder: Path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(folder)],
        capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def test_demo_windows_and_requests(tmp_path: Path):
    root = tmp_path / "demo data"
    result = _run(root)
    assert result.returncode == 0, result.stderr
    paths = DataPaths.from_data_dir(root)
    report = validate_data(paths)
    assert report["files"]["catalog"]["rows"] == 48
    assert report["files"]["requests"]["rows"] == 100
    assert report["checks"]["history_time_max_us"] == -1
    with duckdb.connect() as con:
        con.read_parquet(str(paths.history)).create_view("history")
        con.read_parquet(str(paths.requests)).create_view("requests")
        for day in (-2, -1):
            for shift in (0, -2 * HOUR_US):
                cutoff = day * DAY_US + shift
                contacts, favorites = con.execute(
                    """
                    SELECT count(*), count(f.item_id)
                    FROM history m LEFT JOIN history f
                      ON f.user_id = m.user_id AND f.item_id = m.item_id
                     AND f.event_type = 'favorite'
                     AND f.event_time_offset_us < ?
                    WHERE m.event_type = 'first_text_message'
                      AND m.event_time_offset_us >= ?
                      AND m.event_time_offset_us < ?
                    """,
                    [cutoff, cutoff, cutoff + DAY_US],
                ).fetchone()
                assert (contacts, favorites) == (100, 80)
        views, messages = con.execute(
            """
            SELECT count(*) FILTER (WHERE h.event_type = 'view'
                     AND h.item_id = r.anchor_item_id
                     AND h.event_time_offset_us = r.anchor_view_offset_us),
                   count(*) FILTER (WHERE h.event_type = 'first_text_message')
            FROM requests r JOIN history h USING (user_id)
            """
        ).fetchone()
        assert (views, messages) == (100, 0)


def test_demo_refuses_nonempty_folder(tmp_path: Path):
    original = tmp_path / "existing"
    original.mkdir()
    result = _run(tmp_path)
    assert result.returncode != 0 and "не пуста" in result.stderr
    assert list(tmp_path.iterdir()) == [original]
