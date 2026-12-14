import argparse
from pathlib import Path
from random import Random

import duckdb

MINUTE = 60 * 1_000_000
HOUR = 60 * MINUTE
DAY = 24 * HOUR
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "demo" / "data"


def _examples():
    rng = Random(42)
    events = []
    requests = []
    for day in range(-4, 1):
        cutoff = day * DAY
        for i in range(100):
            user = f"buyer_{day}_{i:02d}"
            start = 1 if i < 50 else 25
            segment = range(start, start + 24)
            anchor = start + i % 24
            options = [item for item in segment if item != anchor]
            favorite, other = rng.sample(options, 2)
            viewed_at = cutoff - 3 * HOUR - rng.randrange(30) * MINUTE
            if day == 0 and i == 0:
                viewed_at = -1
            events.extend([
                (user, favorite, "view", viewed_at - 50 * MINUTE),
                (user, favorite, "favorite", viewed_at - 45 * MINUTE),
                (user, other, "view", viewed_at - 15 * MINUTE),
                (user, anchor, "view", viewed_at),
            ])
            if day < 0:
                target = other if i % 5 == 0 else favorite
                sent_at = cutoff + rng.randint(1, 6) * HOUR
                events.append((user, target, "first_text_message", sent_at))
            else:
                requests.append((f"demo_{i:02d}", user, anchor, viewed_at))
    return events, requests


def generate_demo(data_dir: Path = DEFAULT_DIR) -> Path:
    root = Path(data_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Папка {root} не пуста. Укажите пустую папку через --data-dir.")
    events, requests = _examples()
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE catalog AS
            SELECT i AS item_id,
                   CASE WHEN i <= 24 THEN 1 ELSE 2 END AS microcat_id,
                   i % 4 AS location_id,
                   77 AS region_id
            FROM range(1, 49) t(i)
            """
        )
        con.execute(
            "CREATE TABLE events(user_id VARCHAR, item_id BIGINT, "
            "event_type VARCHAR, event_time_offset_us BIGINT)"
        )
        con.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", events)
        con.execute(
            """
            CREATE TABLE history AS
            SELECT e.*, c.microcat_id, c.location_id, c.region_id
            FROM events e JOIN catalog c USING (item_id)
            ORDER BY event_time_offset_us, user_id, item_id
            """
        )
        con.execute(
            "CREATE TABLE requests(request_id VARCHAR, user_id VARCHAR, "
            "anchor_item_id BIGINT, anchor_view_offset_us BIGINT)"
        )
        con.executemany("INSERT INTO requests VALUES (?, ?, ?, ?)", requests)
        for table in ("catalog", "history", "requests"):
            con.table(table).write_parquet(str(root / f"{table}.parquet"))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Создать учебные данные для рекомендательной системы")

    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR, help="Пустая папка для учебных данных")
    args = parser.parse_args()
    try:
        print(f"Учебные данные готовы в {generate_demo(args.data_dir)}")
    except FileExistsError as error:
        parser.error(str(error))
