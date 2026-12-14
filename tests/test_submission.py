import csv
from pathlib import Path

import duckdb

from scripts.check_answer import check_answer
from scripts.demo_data import generate_demo
from scripts.submit import run


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {r["request_id"]: r["item_ids"] for r in csv.DictReader(stream)}


def test_submission_with_extra_and_missing_region(tmp_path: Path):
    data = generate_demo(tmp_path / "input")
    with duckdb.connect() as con:
        con.read_parquet(str(data / "requests.parquet")).create("all_requests")
        con.table("all_requests").write_parquet(str(data / "requests_extra.parquet"))
        con.sql("SELECT * FROM all_requests LIMIT 12").write_parquet(str(data / "requests.parquet"))
        con.read_parquet(str(data / "catalog.parquet")).create("catalog")
        con.sql("SELECT * FROM catalog UNION ALL SELECT -1, 1, 1, NULL").write_parquet(
            str(data / "catalog.parquet")
        )
    output = tmp_path / "output"
    run(data, tmp_path / "work", output, extra=True)
    main = _read(output / "answer.csv")
    extra = _read(output / "answer_extra.csv")
    assert len(main) == 12
    assert len(extra) == 100
    assert all(main[key] == extra[key] for key in main)
    assert all("-1" not in items.split() for items in extra.values())
    assert check_answer(data, output / "answer.csv")["strict_passed"]
    assert check_answer(data, output / "answer_extra.csv", extra=True)["strict_passed"]

    replay = tmp_path / "replay"
    run(data, tmp_path / "work-main", replay, extra=False)
    assert (replay / "answer.csv").read_bytes() == (output / "answer.csv").read_bytes()
    assert not (replay / "answer_extra.csv").exists()
