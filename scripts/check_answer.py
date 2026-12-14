import argparse
import csv
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from i2i_recommender.data import DataPaths, infer_training_cutoff


BYTE_LIMIT = 5_000_000
INTEGER_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER"}


def _key_type(*types):
    if not set(types).issubset(INTEGER_TYPES):
        return "VARCHAR"
    return types[0] if len(set(types)) == 1 else "BIGINT"


def _counts(con, sql):
    result = con.execute(sql)
    return dict(zip([field[0] for field in result.description], result.fetchone()))


def _load_csv(con, answer):
    con.execute("CREATE TEMP TABLE submission(request_id VARCHAR, item_ids VARCHAR)")
    request_ids, lists = [], []
    bad_spaces = 0

    def flush():
        con.execute(
            "INSERT INTO submission SELECT unnest(?::VARCHAR[]), unnest(?::VARCHAR[])",
            [request_ids, lists],
        )
        request_ids.clear()
        lists.clear()

    with answer.open(encoding="utf-8", newline="") as stream:
        if stream.readline().rstrip("\r\n") != "request_id,item_ids":
            raise ValueError("Ожидается заголовок request_id,item_ids в UTF-8 без BOM")
        rows = csv.reader(stream, strict=True)
        for row in rows:
            if len(row) != 2 or not row[0]:
                raise ValueError(f"Строка {rows.line_num + 1} должна содержать request_id и поле item_ids")
            normalized = " ".join(row[1].split())
            bad_spaces += normalized != row[1]
            request_ids.append(row[0])
            lists.append(normalized)
            if len(request_ids) >= 32768:
                flush()
        if request_ids:
            flush()
    return bad_spaces


def _load_inputs(con, paths, cutoff):
    schemas = {}
    for name, path in paths.as_dict().items():
        table = con.read_parquet(str(path))
        schemas[name] = dict(zip(table.columns, map(str, table.types)))
    catalog, history, queries = schemas["catalog"], schemas["history"], schemas["requests"]
    item_type = _key_type(catalog["item_id"], history["item_id"], queries["anchor_item_id"])
    user_type = _key_type(queries["user_id"], history["user_id"])

    con.execute(f"""
        CREATE TEMP TABLE catalog AS
        SELECT item_id::{item_type} AS item_id, microcat_id, region_id
        FROM read_parquet(?)
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
    """, [str(paths.catalog)])
    empty_keys = [
        f"coalesce(trim({name}), '') = ''" if dtype == "VARCHAR" else f"{name} IS NULL"
        for name, dtype in (("item_id", item_type), ("microcat_id", catalog["microcat_id"]),
                            ("region_id", catalog["region_id"]))
    ]
    if con.execute(f"""
        SELECT count(*) <> count(DISTINCT item_id)
            OR count(*) FILTER (WHERE {" OR ".join(empty_keys)}) > 0 FROM catalog
    """).fetchone()[0]:
        raise ValueError("В каталоге есть пустые ключи или повторяющиеся item_id")

    con.execute(f"""
        CREATE TEMP TABLE queries AS
        SELECT r.request_id::VARCHAR AS request_id, r.user_id::{user_type} AS user_id,
               r.anchor_item_id::{item_type} AS anchor_item_id, a.microcat_id, a.region_id
        FROM read_parquet(?) r
        LEFT JOIN catalog a ON a.item_id = r.anchor_item_id::{item_type}
    """, [str(paths.requests)])
    if con.execute("""
        SELECT count(*) <> count(DISTINCT request_id) OR
               count(*) FILTER (WHERE trim(request_id) = '' OR coalesce(trim(user_id::VARCHAR), '') = ''
                                OR coalesce(trim(anchor_item_id::VARCHAR), '') = '') > 0
        FROM queries
    """).fetchone()[0]:
        raise ValueError("В запросах есть пустые ключи или повторяющиеся request_id")

    con.execute(f"""
        CREATE TEMP TABLE contacts AS
        SELECT DISTINCT h.user_id::{user_type} AS user_id, h.item_id::{item_type} AS item_id
        FROM read_parquet(?) h
        SEMI JOIN queries q ON q.user_id = h.user_id::{user_type}
        WHERE lower(h.event_type::VARCHAR) = 'first_text_message'
          AND h.event_time_offset_us::BIGINT < ?
    """, [str(paths.history), cutoff])
    return item_type


def _shortages(con):
    con.execute("""
        CREATE TEMP TABLE shortages AS
        WITH short AS (
            SELECT * FROM answers WHERE len(ids) < 10 AND microcat_id IS NOT NULL
        ), sizes AS (
            SELECT microcat_id, region_id, count(*) AS n
            FROM catalog SEMI JOIN short USING (microcat_id, region_id)
            GROUP BY microcat_id, region_id
        ), blocked AS (
            SELECT user_id, microcat_id, region_id, count(*) AS n
            FROM contacts SEMI JOIN short USING (user_id)
            JOIN catalog USING (item_id)
            GROUP BY user_id, microcat_id, region_id
        )
        SELECT q.request_id, len(q.ids) AS submitted,
               s.n - coalesce(b.n, 0) - IF(m.item_id IS NULL, 1, 0) AS available
        FROM short q JOIN sizes s USING (microcat_id, region_id)
        LEFT JOIN blocked b USING (user_id, microcat_id, region_id)
        LEFT JOIN contacts m ON m.user_id = q.user_id AND m.item_id = q.anchor_item_id
    """)
    summary = _counts(con, """
        SELECT count(*) FILTER (WHERE available < 10) AS short_with_insufficient_supply,
               count(*) FILTER (WHERE available >= 10) AS short_despite_sufficient_supply,
               count(*) FILTER (WHERE submitted < available) AS short_below_available
        FROM shortages
    """)
    examples = con.execute("""
        SELECT request_id, submitted, available FROM shortages
        ORDER BY submitted < available DESC, request_id LIMIT 10
    """).fetchall()
    summary["short_examples"] = [
        {"request_id": key, "submitted": n, "available": available}
        for key, n, available in examples
    ]
    return summary


def check_answer(data_dir, answer, cutoff_us=None, *, allow_short=False, extra=False):
    paths = DataPaths.from_data_dir(data_dir)
    if extra:
        paths = DataPaths(paths.catalog, paths.history, paths.requests.with_name("requests_extra.parquet"))
    paths.require_all()
    answer = Path(answer)
    answer_bytes = answer.stat().st_size
    with duckdb.connect() as con:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='4GB'")
        con.execute("SET max_temp_directory_size='2GB'")
        con.execute("SET preserve_insertion_order=false")
        bad_spaces = _load_csv(con, answer)
        cutoff = infer_training_cutoff(paths.requests, con=con, cutoff_us=cutoff_us)
        item_type = _load_inputs(con, paths, cutoff)
        con.execute("""
            CREATE TEMP TABLE answers AS
            SELECT request_id, user_id, anchor_item_id, microcat_id, region_id,
                   IF(item_ids = '', [], string_split(item_ids, ' ')) AS ids
            FROM submission LEFT JOIN queries USING (request_id)
        """)
        con.execute("DROP TABLE submission")
        violations = _counts(con, """
            SELECT count(*) AS rows,
                   count(*) - count(DISTINCT request_id) AS duplicate_request_rows,
                   count(*) FILTER (WHERE user_id IS NULL) AS unexpected_request_rows,
                   count(*) FILTER (WHERE len(ids) < 10) AS short_rows,
                   count(*) FILTER (WHERE len(ids) > 10) AS long_rows,
                   count(*) FILTER (WHERE list_unique(ids) <> len(ids)) AS duplicate_item_rows
            FROM answers
        """)
        rows = violations.pop("rows")
        violations["invalid_spacing_rows"] = bad_spaces
        violations["excess_bytes"] = 0 if extra else max(answer_bytes - BYTE_LIMIT, 0)
        violations.update(_counts(con, """
            SELECT count(*) AS requests,
                   count(*) FILTER (WHERE microcat_id IS NULL) AS missing_anchors,
                   (SELECT count(*) FROM queries ANTI JOIN answers USING (request_id)) AS missing_requests
            FROM queries
        """))
        requests = violations.pop("requests")
        violations.update(_counts(con, f"""
            WITH expanded AS (
                SELECT user_id, anchor_item_id, microcat_id, region_id, unnest(ids) AS raw_id
                FROM answers
            ), items AS (
                SELECT user_id, anchor_item_id, microcat_id, region_id,
                       CASE WHEN try_cast(raw_id AS {item_type})::VARCHAR = raw_id
                            THEN try_cast(raw_id AS {item_type}) END AS item_id
                FROM expanded
            )
            SELECT count(*) FILTER (WHERE i.item_id = i.anchor_item_id) AS recommended_anchor,
                   count(*) FILTER (WHERE c.item_id IS NULL) AS inactive_items,
                   count(*) FILTER (WHERE i.microcat_id <> c.microcat_id) AS wrong_microcategory,
                   count(*) FILTER (WHERE i.region_id <> c.region_id) AS wrong_region,
                   count(*) FILTER (WHERE m.item_id IS NOT NULL) AS previous_contacts
            FROM items i LEFT JOIN catalog c USING (item_id)
            LEFT JOIN contacts m ON m.user_id = i.user_id AND m.item_id = i.item_id
        """))
        diagnostics = _shortages(con) if violations["short_rows"] else {}
        accepted_short = (
            allow_short and not diagnostics.get("short_below_available")
            and diagnostics.get("short_with_insufficient_supply") == violations["short_rows"]
        )
        failures = [name for name, count in violations.items() if count
                    and not (accepted_short and name == "short_rows")]
        return {
            "passed": not failures,
            "strict_passed": not any(violations.values()),
            "allow_short": allow_short,
            "extra": extra,
            "answer_bytes": answer_bytes,
            "byte_limit": None if extra else BYTE_LIMIT,
            "cutoff_us": cutoff,
            "requests": requests,
            "rows": rows,
            "violations": violations,
            "diagnostics": diagnostics,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка answer.csv по исходным файлам задания")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--answer", type=Path, default=Path("output/answer.csv"))
    parser.add_argument("--cutoff-us", type=int)
    parser.add_argument("--allow-short", action="store_true", help="Разрешить выдачу всех доступных, если их меньше 10")
    parser.add_argument("--extra", action="store_true", help="Использовать requests_extra.parquet без лимита основного файла")
    args = parser.parse_args(argv)
    try:
        report = check_answer(args.data_dir, args.answer, args.cutoff_us,
                              allow_short=args.allow_short, extra=args.extra)
    except (csv.Error, ValueError, OSError, KeyError, duckdb.Error) as exc:
        print(json.dumps({"passed": False, "strict_passed": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
