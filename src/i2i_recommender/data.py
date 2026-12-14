from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Set

import duckdb


REQUIRED_COLUMNS: Mapping[str, Set[str]] = {
    "catalog": {"item_id", "microcat_id", "location_id", "region_id"},
    "history": {
        "user_id",
        "item_id",
        "event_type",
        "event_time_offset_us",
        "microcat_id",
        "location_id",
        "region_id",
    },
    "requests": {
        "request_id",
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us",
    },
}

KNOWN_EVENTS = {"view", "favorite", "first_text_message"}


@dataclass(frozen=True)
class DataPaths:
    catalog: Path
    history: Path
    requests: Path

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> DataPaths:
        root = Path(data_dir).expanduser().resolve()
        return cls(
            catalog=root / "catalog.parquet",
            history=root / "history.parquet",
            requests=root / "requests.parquet",
        )

    def require_all(self) -> None:
        missing = [str(p) for p in self.as_dict().values() if not p.is_file()]
        if missing:
            raise FileNotFoundError("Не найдены обязательные parquet-файлы:\n  - " + "\n  - ".join(missing))

    def as_dict(self) -> Dict[str, Path]:
        return {"catalog": self.catalog, "history": self.history, "requests": self.requests}


def check_output_paths(
    paths: DataPaths, model_path: Path, output_path: Optional[Path] = None
) -> None:
    protected = [Path(p).expanduser().resolve() for p in paths.as_dict().values()]
    for path in (model_path, output_path):
        if path is None:
            continue
        target = Path(path).expanduser().resolve()
        for source in protected:
            if target == source or (target.exists() and source.exists() and target.samefile(source)):
                raise ValueError(f"Путь для записи {target} совпадает с защищённым файлом {source}")
        protected.append(target)


def _schema(con: duckdb.DuckDBPyConnection, path: Path) -> Dict[str, str]:
    rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()
    return {row[0]: row[1] for row in rows}


def parquet_columns(con: duckdb.DuckDBPyConnection, path: Path) -> Set[str]:
    return set(_schema(con, path))


def _valid_time(column: str) -> str:
    return (
        f"regexp_full_match(CAST({column} AS VARCHAR), '[+-]?[0-9]+') "
        f"AND TRY_CAST({column} AS BIGINT) IS NOT NULL"
    )


def _duplicate_count(con: duckdb.DuckDBPyConnection, path: Path, key: str) -> int:
    return con.execute(
        f"""
        SELECT count(*) FROM (
            SELECT CAST({key} AS VARCHAR)
            FROM read_parquet(?)
            GROUP BY 1 HAVING count(*) > 1
        )
        """,
        [str(path)],
    ).fetchone()[0]


def _check_rows(con: duckdb.DuckDBPyConnection, inputs: Dict[str, Path]) -> dict:
    history = con.execute(
        f"""
        SELECT count(*) FILTER (WHERE user_id IS NULL OR item_id IS NULL
                 OR event_type IS NULL OR event_time_offset_us IS NULL),
               count(*) FILTER (WHERE trim(CAST(user_id AS VARCHAR)) = ''
                 OR regexp_matches(CAST(item_id AS VARCHAR), '[[:space:]]|^$')),
               count(*) FILTER (WHERE event_time_offset_us IS NOT NULL
                 AND NOT ({_valid_time('event_time_offset_us')})),
               list(DISTINCT lower(CAST(event_type AS VARCHAR))),
               min(TRY_CAST(event_time_offset_us AS BIGINT)),
               max(TRY_CAST(event_time_offset_us AS BIGINT))
        FROM read_parquet(?)
        """,
        [str(inputs["history"])],
    ).fetchone()
    checks = {
        "null_history_keys": history[0],
        "invalid_history_ids": history[1],
        "invalid_history_timestamps": history[2],
        "unknown_event_types": sorted(set(history[3] or []) - KNOWN_EVENTS - {None}),
        "history_time_min_us": history[4],
        "history_time_max_us": history[5],
    }
    if "catalog" in inputs:
        catalog = con.execute(
            """
            SELECT count(*) FILTER (WHERE item_id IS NULL OR microcat_id IS NULL
                     OR region_id IS NULL),
                   count(*) FILTER (WHERE regexp_matches(CAST(item_id AS VARCHAR), '[[:space:]]|^$')
                     OR trim(CAST(microcat_id AS VARCHAR)) = ''
                     OR trim(CAST(region_id AS VARCHAR)) = '')
            FROM read_parquet(?)
            """,
            [str(inputs["catalog"])],
        ).fetchone()
        checks["null_catalog_keys"] = catalog[0]
        checks["invalid_catalog_ids"] = catalog[1]
        checks["duplicate_catalog_item_ids"] = _duplicate_count(con, inputs["catalog"], "item_id")
    if "requests" in inputs:
        requests = con.execute(
            f"""
            SELECT count(*) FILTER (WHERE request_id IS NULL OR user_id IS NULL
                     OR anchor_item_id IS NULL OR anchor_view_offset_us IS NULL),
                   count(*) FILTER (WHERE trim(CAST(request_id AS VARCHAR)) = ''
                     OR trim(CAST(user_id AS VARCHAR)) = ''
                     OR regexp_matches(CAST(anchor_item_id AS VARCHAR), '[[:space:]]|^$')),
                   count(*) FILTER (WHERE anchor_view_offset_us IS NOT NULL
                     AND NOT ({_valid_time('anchor_view_offset_us')}))
            FROM read_parquet(?)
            """,
            [str(inputs["requests"])],
        ).fetchone()
        checks["null_request_keys"] = requests[0]
        checks["invalid_request_ids"] = requests[1]
        checks["invalid_request_timestamps"] = requests[2]
        checks["duplicate_request_ids"] = _duplicate_count(con, inputs["requests"], "request_id")
    return checks


def validate_data(
    paths: DataPaths, *,
    raise_on_error: bool = True,
    history_only: bool = False,
) -> Dict[str, object]:
    if history_only:
        if not paths.history.is_file():
            raise FileNotFoundError(f"Не найден файл {paths.history}")
        inputs = {"history": paths.history}
    else:
        paths.require_all()
        inputs = paths.as_dict()

    errors = []
    warnings = []
    files = {}
    report = {"files": files, "errors": errors, "warnings": warnings}
    with duckdb.connect() as con:
        for name, path in inputs.items():
            schema = _schema(con, path)
            missing = sorted(REQUIRED_COLUMNS[name] - schema.keys())
            rows = con.execute("SELECT count(*) FROM read_parquet(?)", [str(path)]).fetchone()[0]
            files[name] = {"path": str(path), "rows": rows, "columns": sorted(schema)}
            if missing:
                errors.append(f"{name}.parquet — отсутствуют колонки {missing}")
            for field in sorted(REQUIRED_COLUMNS[name].intersection(schema)):
                dtype = schema[field]
                fractional = dtype.startswith("DECIMAL") and not dtype.endswith(",0)")
                if field.endswith("_id") and (dtype in {"FLOAT", "DOUBLE"} or fractional):
                    errors.append(f"{name}.{field} имеет тип {dtype}. Храните ID как целое число или строку.")
        if not errors:
            checks = _check_rows(con, inputs)
            report["checks"] = checks
            messages = {
                "duplicate_catalog_item_ids": "catalog.parquet — повторяющиеся item_id",
                "duplicate_request_ids": "requests.parquet — повторяющиеся request_id",
                "null_catalog_keys": "catalog.parquet — NULL в обязательных полях",
                "null_history_keys": "history.parquet — NULL в обязательных полях",
                "null_request_keys": "requests.parquet — NULL в обязательных полях",
                "invalid_catalog_ids": "catalog.parquet — пустые ID или пробелы в item_id",
                "invalid_history_ids": "history.parquet — пустые ID или пробелы в item_id",
                "invalid_request_ids": "requests.parquet — пустые ID или пробелы в anchor_item_id",
                "invalid_history_timestamps": "history.parquet — неверное время event_time_offset_us",
                "invalid_request_timestamps": "requests.parquet — неверное время anchor_view_offset_us",
            }
            for key, message in messages.items():
                if checks.get(key):
                    errors.append(f"{message} — {checks[key]}")
            if checks["unknown_event_types"]:
                warnings.append("Неизвестные event_type будут пропущены — " + ", ".join(checks["unknown_event_types"]))
    if errors and raise_on_error:
        raise ValueError("Ошибки данных\n- " + "\n- ".join(errors))
    return report


def infer_training_cutoff(
    requests_path: Path, *,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    cutoff_us: Optional[int] = None,
) -> int:
    owns_connection = con is None
    connection = con if con is not None else duckdb.connect()
    try:
        maximum, invalid = connection.execute(
            f"""
            SELECT max(TRY_CAST(anchor_view_offset_us AS BIGINT)),
                   count(*) FILTER (WHERE anchor_view_offset_us IS NULL
                     OR NOT ({_valid_time('anchor_view_offset_us')}))
            FROM read_parquet(?)
            """,
            [str(requests_path)],
        ).fetchone()
        if maximum is None or invalid:
            raise ValueError("requests.parquet пуст или содержит некорректные anchor_view_offset_us")
        if cutoff_us is not None:
            if maximum > cutoff_us:
                raise ValueError(f"Последний anchor_view_offset_us ({maximum}) позже --cutoff-us ({cutoff_us})")
            return cutoff_us
        if maximum > 0:
            raise ValueError("Для положительных anchor_view_offset_us укажите общий момент через --cutoff-us.")
        return 0
    finally:
        if owns_connection:
            connection.close()
