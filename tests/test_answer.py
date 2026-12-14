import csv
import json

import duckdb
import pytest

from scripts.check_answer import check_answer, main
from scripts import check_answer as checker


TEN = "01 02 03 04 05 06 07 08 09 -10"


@pytest.fixture
def inputs(tmp_path):
    with duckdb.connect() as con:
        con.sql("""
            SELECT i AS item_id, c AS microcat_id, 'l' AS location_id, r AS region_id
            FROM (VALUES
                ('a', 'many', '77'), ('01', 'many', '77'), ('02', 'many', '77'),
                ('03', 'many', '77'), ('04', 'many', '77'), ('05', 'many', '77'),
                ('06', 'many', '77'), ('07', 'many', '77'), ('08', 'many', '77'),
                ('09', 'many', '77'), ('-10', 'many', '77'), ('blocked', 'many', '77'),
                ('b', 'few', '77'), ('y', 'few', '77'), ('z', 'few', '77'),
                ('other', 'many', '78')
            ) t(i, c, r)
        """).write_parquet(str(tmp_path / "catalog.parquet"))
        con.sql("""
            SELECT u AS user_id, i AS item_id, k AS event_type, t AS event_time_offset_us
            FROM (VALUES
                ('001', 'blocked', 'FIRST_TEXT_MESSAGE', -5000000000000),
                ('001', 'blocked', 'first_text_message', -1),
                ('001', '01', 'first_text_message', 0),
                ('001', '02', 'first_text_message', 1),
                ('001', '03', 'favorite', -2),
                ('1', '04', 'first_text_message', -2),
                ('001', 'b', 'first_text_message', -5),
                ('001', 'z', 'first_text_message', -3)
            ) t(u, i, k, t)
        """).write_parquet(str(tmp_path / "history.parquet"))
    return tmp_path, tmp_path / "answer.csv"


def _write(inputs, requests, answers):
    root, answer = inputs
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE queries(request_id VARCHAR, user_id VARCHAR, anchor_item_id VARCHAR,
                                 anchor_view_offset_us BIGINT)
        """)
        con.executemany("INSERT INTO queries VALUES (?, '001', ?, -10)", requests)
        con.table("queries").write_parquet(str(root / "requests.parquet"))
    with answer.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["request_id", "item_ids"])
        writer.writerows(answers)
    return ["--data-dir", str(root), "--answer", str(answer)]


def test_accepts_exact_ids_and_observes_cutoff(inputs, capsys):
    args = _write(inputs, [("001", "a"), ("1", "a"), ('q,"\r\n', "a")],
                  [("1", TEN), ('q,"\r\n', TEN), ("001", TEN)])
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == result["requests"] == 3
    assert result["strict_passed"]
    assert main([*args, "--cutoff-us", "1"]) == 1
    later = json.loads(capsys.readouterr().out)
    assert later["violations"]["previous_contacts"] == 3


def test_enforces_request_set_and_all_item_filters(inputs):
    _write(inputs, [("001", "a"), ("002", "a")], [
        ("001", "1 a blocked y other 05 06 07 08 08"),
        ("001", TEN),
        ("1", TEN),
    ])
    report = check_answer(*inputs)
    assert not report["strict_passed"]
    for field in ("duplicate_request_rows", "unexpected_request_rows", "missing_requests",
                  "duplicate_item_rows", "recommended_anchor", "inactive_items",
                  "wrong_microcategory", "wrong_region", "previous_contacts"):
        assert report["violations"][field] == 1


def test_shortage_counts_union_of_contacts_and_anchor_and_still_fails(inputs, capsys):
    args = _write(inputs, [("short", "b"), ("empty", "b"), ("miss", "a"), ("absent", "x")], [
        ("short", "y"), ("empty", ""), ("miss", "01 02"), ("absent", ""),
    ])
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["strict_passed"]
    assert report["violations"]["short_rows"] == 4
    assert report["violations"]["missing_anchors"] == 1
    diagnostics = report["diagnostics"]
    assert diagnostics["short_with_insufficient_supply"] == 2
    assert diagnostics["short_despite_sufficient_supply"] == 1
    assert diagnostics["short_below_available"] == 2
    assert {e["request_id"]: e["available"] for e in diagnostics["short_examples"]} == {
        "short": 1, "empty": 1, "miss": 10,
    }


@pytest.mark.parametrize("separator", ["  ", "\t", "\u00a0", "\n"])
def test_only_single_ascii_spaces_allowed(inputs, separator):
    _write(inputs, [("q", "a")], [("q", TEN.replace(" ", separator, 1))])
    assert check_answer(*inputs)["violations"]["invalid_spacing_rows"] == 1


def test_long_list_rejected(inputs):
    _write(inputs, [("q", "a")], [("q", TEN + " 01")])
    assert check_answer(*inputs)["violations"]["long_rows"] == 1


@pytest.mark.parametrize("malformed", [
    b"\xef\xbb\xbfrequest_id,item_ids\n",
    b"request_id,item_ids\nq,\xff\n",
    b"request_id;item_ids\n",
    b"request_id,item_ids\nq,1,2\n",
    b"request_id,item_ids\n\n",
    b'request_id,item_ids\nq,"oops\n',
])
def test_cli_rejects_malformed_csv(inputs, capsys, malformed):
    args = _write(inputs, [("q", "a")], [])
    inputs[1].write_bytes(malformed)
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["error"]


def test_missing_all_requests_is_not_success(inputs):
    _write(inputs, [("q", "a")], [])
    report = check_answer(*inputs)
    assert report["violations"]["missing_requests"] == 1
    assert not report["strict_passed"]


def test_allow_short_requires_all_available_items(inputs, capsys):
    args = _write(inputs, [("q", "b")], [("q", "y")])
    assert main(args + ["--allow-short"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] and not result["strict_passed"]
    assert result["answer_bytes"] == inputs[1].stat().st_size
    assert result["byte_limit"] == 5_000_000
    _write(inputs, [("q", "b")], [("q", "")])
    assert not check_answer(*inputs, allow_short=True)["passed"]
    _write(inputs, [("q", "b")], [("q", "z")])
    assert not check_answer(*inputs, allow_short=True)["passed"]
    _write(inputs, [("q", "other")], [("q", "")])
    assert check_answer(*inputs, allow_short=True)["passed"]
    _write(inputs, [("q", "x")], [("q", "")])
    assert not check_answer(*inputs, allow_short=True)["passed"]


def test_extra_uses_separate_requests_and_primary_size_limit(inputs, monkeypatch, capsys):
    root, answer = inputs
    args = _write(inputs, [("primary", "a")], [("primary", TEN)])
    monkeypatch.setattr(checker, "BYTE_LIMIT", answer.stat().st_size - 1)
    result = check_answer(*inputs)
    assert not result["passed"]
    assert result["violations"]["excess_bytes"] == 1
    with duckdb.connect() as con:
        con.sql("""
            SELECT 'extra_key' AS request_id, '001' AS user_id,
                   'a' AS anchor_item_id, -10 AS anchor_view_offset_us
        """).write_parquet(str(root / "requests_extra.parquet"))
    assert not check_answer(*inputs, extra=True)["passed"]
    answer.write_text(f"request_id,item_ids\nextra_key,{TEN}\n", encoding="utf-8")
    assert main(args + ["--extra"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] and result["strict_passed"]
    assert result["byte_limit"] is None


def test_integer_parquet_keys_require_exact_textual_ids(tmp_path):
    with duckdb.connect() as con:
        con.sql("""
            SELECT i::INTEGER AS item_id, 1 AS microcat_id, 2 AS region_id
            FROM range(12) t(i)
        """).write_parquet(str(tmp_path / "catalog.parquet"))
        con.sql("""
            SELECT 11 AS user_id, 11 AS item_id, 'first_text_message' AS event_type,
                   -4 AS event_time_offset_us
        """).write_parquet(str(tmp_path / "history.parquet"))
        con.sql("""
            SELECT 1 AS request_id, 11 AS user_id, 0 AS anchor_item_id,
                   -2 AS anchor_view_offset_us
        """).write_parquet(str(tmp_path / "requests.parquet"))
    answer = tmp_path / "answer.csv"
    for token, expected in (("1", True), ("01", False), ("1.0", False), ("+1", False), ("11", False)):
        answer.write_text(f"request_id,item_ids\n1,{token} 2 3 4 5 6 7 8 9 10\n", encoding="utf-8")
        report = check_answer(tmp_path, answer)
        assert report["passed"] == expected
        if token == "11":
            assert report["violations"]["previous_contacts"] == 1
