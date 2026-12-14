import argparse
import csv
import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from i2i_recommender.config import DAY_US, HOUR_US

START = time.monotonic()


def log(message):
    print(f"{time.monotonic() - START:7.1f}s  {message}", file=sys.stderr, flush=True)


def connection(data, work):
    work.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"threads": 6, "memory_limit": "4GB", "preserve_insertion_order": False})
    con.execute("SET temp_directory = ?", [str(work / "spill")])
    con.execute("SET max_temp_directory_size = '7GB'")
    for name in ("catalog", "history", "requests", "requests_extra"):
        path = data / f"{name}.parquet"
        if path.is_file():
            con.read_parquet(str(path)).create_view(name)
    return con


def export(con, sql, path):
    tmp = path.with_suffix(".tmp")
    con.sql(sql).write_parquet(str(tmp))
    os.replace(tmp, path)
    log(path.name)


def prepare(con, work, cutoff):
    day = DAY_US
    con.execute(f"""
        CREATE TEMP VIEW past AS SELECT user_id, item_id, microcat_id, region_id,
               event_time_offset_us AS t, event_type AS kind
        FROM history WHERE event_time_offset_us < {cutoff}
    """)
    export(con, """
        SELECT DISTINCT user_id, item_id FROM past WHERE kind='first_text_message'
    """, work / "contacts.parquet")
    if cutoff < 0:
        # Итоговый каталог уже отражает изменения после исторического среза.
        con.execute(f"""
            CREATE TEMP TABLE asof_catalog AS
            SELECT item_id, arg_max(microcat_id, t) AS microcat_id,
                   arg_max(region_id,t) AS region_id, arg_max(location_id,t) AS location_id
            FROM (SELECT item_id, microcat_id, region_id, location_id, event_time_offset_us AS t
                  FROM history WHERE event_time_offset_us < {cutoff}) h
            GROUP BY item_id
        """)
    source = "asof_catalog" if cutoff < 0 else "catalog"
    export(con, f"""
        WITH stats AS (
            SELECT item_id, count(*) FILTER (WHERE kind='view')::INT AS views,
                   count(*) FILTER (WHERE kind='favorite')::INT AS favorites,
                   count(*) FILTER (WHERE kind='first_text_message')::INT AS messages,
                   count(*) FILTER (WHERE t >= {cutoff-day})::INT AS activity,
                   max(t) AS last_activity
            FROM past WHERE t >= {cutoff-7*day} GROUP BY item_id
        )
        SELECT c.*, coalesce(s.views,0) AS views, coalesce(s.favorites,0) AS favorites,
               coalesce(s.messages,0) AS messages, coalesce(s.activity,0) AS activity,
               coalesce(({cutoff}-s.last_activity)/{HOUR_US}, 192)::FLOAT AS age_hours,
               (coalesce(s.activity,0)*2 + coalesce(s.views,0) + coalesce(s.favorites,0)*3
                + coalesce(s.messages,0)*9)::INT AS popularity
        FROM {source} c LEFT JOIN stats s USING(item_id)
    """, work / "items.parquet")
    con.read_parquet(str(work / "items.parquet")).create_view("items")
    export(con, """
        SELECT item_id,microcat_id,region_id,row_number() OVER (
            PARTITION BY microcat_id,region_id ORDER BY popularity DESC,item_id
        ) AS pop_rank
        FROM items QUALIFY pop_rank<=150
    """, work / "popular.parquet")
    export(con, """
        SELECT item_id,microcat_id,region_id,location_id,row_number() OVER (
            PARTITION BY microcat_id,region_id,location_id ORDER BY popularity DESC,item_id
        ) AS local_rank
        FROM items QUALIFY local_rank<=25
    """, work / "local.parquet")


def tables(con, folder):
    for name in ("items", "contacts", "popular", "local"):
        con.read_parquet(str(folder / f"{name}.parquet")).create_view(name, replace=True)


def queries(con, cutoff, source):
    if cutoff < 0:
        con.execute(f"""
            CREATE TEMP TABLE targets AS
            SELECT DISTINCT h.user_id,h.item_id
            FROM history h ANTI JOIN contacts USING(user_id,item_id)
            WHERE event_type='first_text_message'
              AND event_time_offset_us >= {cutoff} AND event_time_offset_us < {cutoff+DAY_US}
        """)
        log("training labels")
        con.execute("""
            CREATE TEMP TABLE t_segments AS
            SELECT t.user_id,t.item_id, i.microcat_id,i.region_id
            FROM targets t JOIN items i USING(item_id)
        """)
        con.execute(f"""
            CREATE TEMP TABLE t_recent AS
                SELECT h.user_id,h.item_id AS anchor_item_id,max(h.event_time_offset_us) AS anchor_view_offset_us
                FROM history h SEMI JOIN targets USING(user_id)
                WHERE h.event_type='view' AND h.event_time_offset_us >= {cutoff-6*HOUR_US}
                  AND h.event_time_offset_us < {cutoff}
                GROUP BY h.user_id,h.item_id
        """)
        log("recent training anchors")
        con.execute("""
            CREATE TEMP TABLE training_requests AS
            WITH matched AS MATERIALIZED (
                SELECT r.*, a.microcat_id, a.region_id
                FROM t_recent r JOIN items a ON r.anchor_item_id=a.item_id
            ), eligible AS (
                SELECT DISTINCT r.user_id,r.anchor_item_id,r.anchor_view_offset_us
                FROM matched r JOIN t_segments t USING(user_id, microcat_id, region_id)
                WHERE r.anchor_item_id<>t.item_id
            )
            SELECT row_number() OVER (ORDER BY user_id, anchor_item_id)::VARCHAR AS request_id, *
            FROM eligible
            QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY anchor_view_offset_us DESC,anchor_item_id) <= 4
            ORDER BY hash(user_id,anchor_item_id),user_id,anchor_item_id LIMIT 18000
        """)
        source = "training_requests"
    con.execute(f"""
        CREATE TEMP TABLE queries AS
        SELECT row_number() OVER (ORDER BY q.user_id,q.request_id)::INT AS seq,
               q.*, a.microcat_id,a.region_id,a.location_id
        FROM {source} q LEFT JOIN items a ON a.item_id=q.anchor_item_id
    """)
    count = con.execute("SELECT count(*) FROM queries").fetchone()[0]
    log(f"{count} queries")
    return count


def profiles(con, cutoff, path):
    export(con, f"""
        WITH recent AS (
            SELECT h.user_id, h.item_id, max(event_time_offset_us) AS last_seen,
                   min(event_time_offset_us) AS first_seen,
                   count(DISTINCT event_time_offset_us) FILTER (WHERE event_type='view')::INT AS user_views,
                   max(event_time_offset_us) FILTER (WHERE event_type='favorite') AS favorite_time
            FROM history h SEMI JOIN queries USING(user_id)
            WHERE h.event_time_offset_us >= {cutoff-14*DAY_US} AND h.event_time_offset_us < {cutoff}
              AND h.event_type IN ('view','favorite')
            GROUP BY h.user_id,h.item_id
        )
        SELECT r.*, i.microcat_id,i.region_id
        FROM recent r ANTI JOIN contacts USING(user_id,item_id)
        JOIN items i USING(item_id)
    """, path)


def read_inputs(con, folder, cutoff, source, prefix):
    tables(con, folder)
    n = queries(con, cutoff, source)
    profile = folder / f"{prefix}_profiles.parquet"
    profiles(con, cutoff, profile)
    return n


def load_features(con, folder, prefix):
    for name in ("pairs", "profiles"):
        file = "pairs.parquet" if name == "pairs" else f"{prefix}_profiles.parquet"
        con.read_parquet(str(folder / file)).create_view(name, replace=True)


def candidates(con, start, stop, cutoff):
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE batch AS
        SELECT * FROM queries WHERE seq>{start} AND seq<={stop}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE personal AS
        SELECT b.seq,p.item_id,p.user_views,p.last_seen,p.first_seen,p.favorite_time,
               row_number() OVER (PARTITION BY b.seq ORDER BY p.last_seen DESC,p.item_id) AS seen_rank,
               count(*) OVER (PARTITION BY b.seq) AS user_depth
        FROM batch b JOIN profiles p USING(user_id,microcat_id,region_id)
        WHERE p.item_id<>b.anchor_item_id
        QUALIFY row_number() OVER (
            PARTITION BY b.seq
            ORDER BY (p.favorite_time IS NOT NULL)::INT + ln(p.user_views+1)
                     + 3*exp((p.last_seen - ({cutoff}))/{DAY_US}.0)
                     + exp(-abs(p.last_seen-b.anchor_view_offset_us)/{HOUR_US}.0) DESC,
                     p.last_seen DESC,p.item_id
        )<=35
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE pool AS
        WITH sources AS (
            SELECT seq,item_id,0 AS direct,0::FLOAT AS affinity,0 AS support,
                   0 AS global_pos,0 AS local_pos
            FROM personal
            UNION ALL
            SELECT seq,p.item_id,p.pair_rank,p.pair_score,p.pair_users,0,0
            FROM batch JOIN pairs p USING(anchor_item_id)
            UNION ALL
            SELECT seq,p.item_id,0,0,0,p.pop_rank,0
            FROM batch JOIN popular p USING(microcat_id,region_id) WHERE p.pop_rank<=30
            UNION ALL
            SELECT seq,l.item_id,0,0,0,0,l.local_rank
            FROM batch JOIN local l USING(microcat_id,region_id,location_id) WHERE l.local_rank<=15
        ), merged AS (
            SELECT seq,item_id,max(direct)::INT AS direct,max(affinity) AS affinity,
                   max(support) AS support,max(global_pos)::INT AS global_pos,
                   max(local_pos)::INT AS local_pos FROM sources GROUP BY seq,item_id
        ), allowed AS MATERIALIZED (
            SELECT m.*, b.user_id, b.microcat_id, b.region_id
            FROM merged m JOIN batch b USING(seq)
            ANTI JOIN contacts f ON b.user_id=f.user_id AND m.item_id=f.item_id
            WHERE m.item_id<>b.anchor_item_id
        )
        SELECT x.* EXCLUDE(microcat_id,region_id),i.location_id,i.views,i.favorites,
               i.messages,i.activity,i.age_hours,i.popularity
        FROM allowed x JOIN items i USING(item_id,microcat_id,region_id)
    """)


def feature_batch(con, cutoff, *, with_labels=False):
    label = "(t.item_id IS NOT NULL)::INT" if with_labels else "0"
    labels_join = "LEFT JOIN targets t ON x.user_id=t.user_id AND x.item_id=t.item_id" if with_labels else ""
    result = con.sql(f"""
        SELECT x.seq,x.item_id,{label} AS target,
               x.direct,x.affinity,x.support,x.global_pos,x.local_pos,
               x.views,x.favorites,x.messages,x.activity,x.age_hours,x.popularity,
               (x.messages+1.0)/(x.views+20.0) AS conversion,
               (x.favorites+1.0)/(x.views+20.0) AS save_rate,
               (x.activity+1.0)/(1+x.views+x.messages+x.favorites) AS trend,
               coalesce(x.location_id=b.location_id,false)::INT AS same_location,
               coalesce(p.user_views,0) AS user_views,(p.favorite_time IS NOT NULL)::INT AS saved,
               coalesce(({cutoff}-p.favorite_time)/{HOUR_US},-1) AS favorite_age,
               coalesce(({cutoff}-p.last_seen)/{HOUR_US},-1) AS last_age,
               coalesce((p.last_seen-p.first_seen)/{HOUR_US},-1) AS span_hours,
               coalesce(abs(p.last_seen-b.anchor_view_offset_us)/{HOUR_US},-1) AS anchor_gap,
               coalesce((p.last_seen>=b.anchor_view_offset_us)::INT,0) AS after_anchor,
               coalesce(p.seen_rank,0) AS seen_rank,
               max(coalesce(p.user_depth,0)) OVER (PARTITION BY x.seq) AS depth,
               ({cutoff}-b.anchor_view_offset_us)/{HOUR_US} AS anchor_age
        FROM pool x JOIN batch b USING(seq)
        LEFT JOIN personal p ON x.seq=p.seq AND x.item_id=p.item_id
        {labels_join}
        ORDER BY x.seq, (p.favorite_time IS NOT NULL) DESC, p.last_seen DESC NULLS LAST,
                 x.affinity DESC,x.popularity DESC,x.item_id
    """)
    names = result.columns[3:]
    arrays = result.fetchnumpy()
    matrix = np.column_stack([arrays[k].astype(np.float32, copy=False) for k in names])
    return arrays["seq"], arrays["item_id"], arrays["target"], matrix, names


def train(con, folder, cutoff):
    from catboost import CatBoostRanker, Pool
    from i2i_recommender.ranker import _group_weights

    tables(con, folder)
    for name in ("queries", "targets"):
        con.read_parquet(str(folder / f"{name}.parquet")).create_view(name, replace=True)
    load_features(con, folder, "fit")
    candidates(con, 0, 18000, cutoff)
    seq, _, y, x, names = feature_batch(con, cutoff, with_labels=True)
    _, starts, sizes = np.unique(seq, return_index=True, return_counts=True)
    positives = np.add.reduceat(y, starts)
    # PairLogit требует хотя бы одну пару из положительного и отрицательного примеров.
    mixed = (positives > 0) & (positives < sizes)
    keep = np.repeat(mixed, sizes)
    log(f"{mixed.sum()} groups, {keep.sum()} examples, {y[keep].sum()} contacts")
    pool = Pool(x[keep], label=y[keep], group_id=seq[keep], feature_names=names,
                group_weight=_group_weights(y[keep], sizes[mixed]), thread_count=6)
    model = CatBoostRanker(loss_function="PairLogit", iterations=160, depth=6, learning_rate=0.075,
                            random_seed=42, thread_count=6, verbose=False, allow_writing_files=False)
    model.fit(pool)
    model.save_model(str(folder / "submission.cbm"))
    log("CatBoost fitted")


def complete_short(con, output):
    partial = [key for key, values in output.items() if len(values) < 10]
    if not partial:
        return
    rows = con.execute("""
        WITH short AS MATERIALIZED (
            SELECT * FROM queries WHERE request_id IN (SELECT unnest(?::VARCHAR[]))
        )
        SELECT q.request_id,i.item_id
        FROM short q JOIN items i USING(microcat_id,region_id)
        ANTI JOIN contacts f ON q.user_id=f.user_id AND i.item_id=f.item_id
        WHERE i.item_id<>q.anchor_item_id
        QUALIFY row_number() OVER (PARTITION BY request_id ORDER BY popularity DESC,i.item_id)<=10
        ORDER BY q.request_id,popularity DESC,i.item_id
    """, [partial]).fetchall()
    for key, item in rows:
        if len(output[key]) < 10 and item not in output[key]:
            output[key].append(item)


def rank_queries(con, model_file, source, cutoff, batch_size=12000, *, candidate_lists=None):
    from catboost import CatBoostRanker

    model = CatBoostRanker()
    model.load_model(str(model_file))
    keys = [r[0] for r in con.sql("SELECT request_id FROM queries ORDER BY seq").fetchall()]
    count = len(keys)
    output = dict.fromkeys(keys, ())
    if len(output) != count:
        raise ValueError("Повторяющийся request_id")
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        candidates(con, start, stop, cutoff)
        seq, ids, _, x, names = feature_batch(con, cutoff)
        if names != model.feature_names_:
            raise ValueError("Несовместимая модель")
        if len(seq):
            scores = model.predict(x, thread_count=6)
            groups, starts, sizes = np.unique(seq, return_index=True, return_counts=True)
            for idx, lo, size in zip(groups, starts, sizes):
                if candidate_lists is not None:
                    candidate_lists[keys[idx - 1]] = ids[lo:lo + size].tolist()
                order = np.argsort(-scores[lo:lo + size], kind="stable")[:10]
                output[keys[idx - 1]] = ids[lo + order].tolist()
            del x, seq, ids, scores
        log(f"{source} {stop}/{count}")
    for key in keys:
        if not output[key]:
            output[key] = []
    complete_short(con, output)
    return output


def predict(con, folder, model_file, prefix, source, answer, batch_size=12000):
    tables(con, folder)
    queries(con, 0, source)
    load_features(con, folder, prefix)
    output = rank_queries(con, model_file, source, 0, batch_size)
    answer.parent.mkdir(exist_ok=True, parents=True)
    tmp = answer.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        writer.writerows((key, " ".join(map(str, output[key]))) for key in sorted(output))
    os.replace(tmp, answer)
    log(f"{answer.name}, {answer.stat().st_size} bytes, {sum(len(v) < 10 for v in output.values())} short")


def build_snapshot(data, folder, cutoff, *, extra=False):
    from scripts.submit_pairs import build_pairs

    with connection(data, folder) as con:
        prepare(con, folder, cutoff)
    with connection(data, folder) as con:
        tables(con, folder)
        if cutoff < 0:
            queries(con, cutoff, None)
            profiles(con, cutoff, folder / "fit_profiles.parquet")
            export(con, "SELECT * FROM queries", folder / "queries.parquet")
            export(con, "SELECT * FROM targets", folder / "targets.parquet")
        elif extra:
            con.execute("""
                CREATE TEMP VIEW queries AS
                SELECT anchor_item_id FROM requests
                UNION ALL SELECT anchor_item_id FROM requests_extra
            """)
        else:
            queries(con, cutoff, "requests")
        build_pairs(con, folder / "pairs.parquet", cutoff)


def run(data, work, output, extra):
    from scripts.check_answer import check_answer

    build_snapshot(data, work / "train", -DAY_US)
    with connection(data, work / "train") as con:
        train(con, work / "train", -DAY_US)
    build_snapshot(data, work / "final", 0, extra=extra)

    for prefix, source, name in (("main", "requests", "answer.csv"), ("extra", "requests_extra", "answer_extra.csv")):
        if prefix == "extra" and not extra:
            continue
        folder = work / "final"
        with connection(data, folder) as con:
            read_inputs(con, folder, 0, source, prefix)
        with connection(data, folder) as con:
            predict(con, folder, work / "train" / "submission.cbm", prefix, source, work / name)
        result = check_answer(data, work / name, allow_short=True, extra=prefix == "extra")
        if not result["passed"]:
            raise ValueError(result)
        output.mkdir(exist_ok=True, parents=True)
        os.replace(work / name, output / name)
        log(f"Verified {output / name}")


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser(description="Собрать и проверить ответы для public_dataset")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir, prefix="build-") as directory:
        run(args.data_dir, Path(directory), args.output_dir, args.extra)
