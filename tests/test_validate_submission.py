import duckdb

from scripts.demo_data import generate_demo
from scripts.validate_submission import validate, validation_targets


def test_validate_on_demo_does_not_write_answers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = generate_demo(tmp_path / "data")
    report = validate(data, tmp_path / "work")

    # У каждого из 100 покупателей три просмотра, один из них стал целью.
    assert report["requests"] == report["targets"] == 200
    assert report["pools_over_100"] == 0
    assert 0 <= report["ndcg@10"] <= 1
    assert report["recall@100"] == 1
    assert not list(tmp_path.rglob("answer*.csv"))


def test_validation_targets_include_missed_items_and_exclude_other_segments():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE queries AS SELECT 'q' AS request_id, 'u' AS user_id,
                1 AS anchor_item_id, 10 AS microcat_id, 77 AS region_id;
            CREATE TABLE items AS SELECT * FROM (VALUES
                (1, 10, 77), (2, 10, 77), (3, 10, 77), (4, 20, 77), (5, 10, 78), (6, 10, 77)
            ) i(item_id, microcat_id, region_id);
            CREATE TABLE targets AS SELECT * FROM (VALUES
                ('u', 1), ('u', 2), ('u', 3), ('u', 4), ('u', 5), ('other', 6)
            ) t(user_id, item_id);
            CREATE TABLE pool AS SELECT 'q' AS request_id, 2 AS item_id;
        """)
        assert validation_targets(con) == {"q": {2, 3}}
