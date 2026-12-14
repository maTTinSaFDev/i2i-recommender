import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from random import Random
from statistics import fmean

import duckdb

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "47348b5473db1581f11757fd038971e45231e4de"
HOUR = 3_600_000_000
DAY = HOUR * 24


def large_history(path, seed=42):
    rng = Random(seed)
    rows = []

    def add(user, item, kind, t):
        rows.append((user, item, kind, t, item // 400, item % 5, 77))

    for item in range(800):
        for i in range(1 + (item % 20) // 4):
            add(f"seed_{i}_{item % 24}", item, "view", -16 * DAY - item * 7 * HOUR)
    for day in range(-10, 0):
        cutoff = day * DAY
        for i in range(120):
            user = f"u{day}_{i}"
            base = rng.randrange(2) * 400
            topic = base + 20 * rng.randrange(20)
            interests = range(topic, topic + 20)
            anchor, favorite, repeat, other, unseen = rng.sample(interests, 5)
            last = cutoff - rng.randrange(1, 5 * HOUR)
            first = last - rng.choice([1, 3, 10, 20, 32]) * HOUR
            add(user, favorite, "view", first)
            if rng.random() < 0.7:
                add(user, favorite, "favorite", first + HOUR // 20)
            add(user, repeat, "view", first - HOUR // 4)
            add(user, repeat, "view", first + HOUR // 4)
            add(user, other, "view", last - HOUR // 5)
            add(user, anchor, "view", last)
            if rng.random() < 0.8:
                target = rng.choices([favorite, repeat, other, unseen], [3, 2, 2, 3])[0]
                add(user, target, "first_text_message", cutoff + rng.randrange(1, 12 * HOUR))
    add("end", 0, "view", -1)
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE events (
            user_id VARCHAR, item_id BIGINT, event_type VARCHAR, event_time_offset_us BIGINT,
            microcat_id BIGINT, location_id BIGINT, region_id BIGINT)""")
        con.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        con.table("events").order("event_time_offset_us, user_id, item_id").write_parquet(str(path))


def original_sources(root):
    archive = subprocess.check_output(["git", "archive", "--format=zip", ORIGINAL,
                                       "src/i2i_recommender"], cwd=ROOT)
    package = root / "i2i_recommender"
    package.mkdir()
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        for name in files.namelist():
            if name.endswith(".py"):
                (package / Path(name).name).write_bytes(files.read(name))
    return root


def evaluate(src, history, times, work, options):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(src),
               str(history), str(work), json.dumps(times), json.dumps(options)]
    return json.loads(subprocess.check_output(command, encoding="utf-8"))


def worker(src, history, work, times, options):
    sys.path.insert(0, src)
    from i2i_recommender.config import ModelConfig
    from i2i_recommender.evaluation import evaluate_temporal
    from i2i_recommender.split import prepare_split

    folder = Path(work)
    results = []
    for cutoff in json.loads(times):
        cfg = ModelConfig(**json.loads(options))
        _, observed, labels = prepare_split(Path(history), folder / "catalog.parquet",
                                            folder / "queries.parquet", cutoff, DAY)
        if observed < cutoff + DAY:
            raise ValueError(f"Неполное окно разметки для среза {cutoff}")
        with duckdb.connect() as con:
            queries = con.read_parquet(str(folder / "queries.parquet")).order("request_id").fetchall()
        digest = hashlib.sha256(json.dumps([queries, labels], sort_keys=True).encode()).hexdigest()
        report = evaluate_temporal(catalog_path=folder / "catalog.parquet", history_path=Path(history),
                                   model_path=folder / "index.duckdb", ranker="catboost",
                                   cutoff_us=cutoff, config=cfg)
        key = "metrics_requests_with_relevant"
        row = dict(cutoff_us=cutoff, sample_sha256=digest, **report[key])
        row["ndcg_all"] = report["metrics_all_requests"]["ndcg@10"]
        row["coverage_at_10"] = report["coverage_at_10"]
        row["baseline_ndcg"] = report["baseline"][key]["ndcg@10"]
        if "favorite" in report:
            row["favorite_ndcg"] = report["favorite"][key]["ndcg@10"]
            row["segments"] = {name: report["segments"][name] for name in ("target_seen", "target_unseen")}
        stats = report["training"]["catboost"]
        for field in ("groups", "trees", "loss", "validation_scores"):
            if field in stats:
                row[field] = stats[field]
        results.append(row)
    print(json.dumps(results))


def average(rows):
    keys = ("ndcg@10", "recall@100", "recall@10", "recall@50", "oracle_ndcg@10",
            "ndcg_all", "baseline_ndcg", "favorite_ndcg", "coverage_at_10")
    positives = [row for row in rows if row["requests_with_relevant"]]
    means = {}
    for key in keys:
        if key in rows[0]:
            group = rows if key in ("ndcg_all", "coverage_at_10") else positives
            means[key] = fmean(r[key] for r in group) if group else None
    return means


def main():
    parser = argparse.ArgumentParser(description="Сравнить версии рекомендательной системы")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--cutoffs-us", type=int, nargs="+")
    parser.add_argument("--dataset", choices=["demo", "large", "both"], default="both")
    parser.add_argument("--versions", nargs="+", choices=["before", "after", "als", "auto"])
    parser.add_argument("--seed", type=int, default=42, help="Случайное зерно большого набора")
    parser.add_argument("--loss", default="pairlogit-normalized")
    parser.add_argument("--training-windows", type=int, default=7)
    args = parser.parse_args()
    if bool(args.history) != bool(args.cutoffs_us):
        parser.error("--history и --cutoffs-us указываются вместе")
    if args.versions is None or "before" in args.versions:
        try:
            found = subprocess.run(
                ["git", "cat-file", "-e", ORIGINAL + "^{commit}"],
                cwd=ROOT, capture_output=True,
            ).returncode == 0
        except FileNotFoundError:
            found = False
        if args.versions is None:
            args.versions = (["before"] if found else []) + ["after", "als", "auto"]
            if not found:
                print("Исходная ревизия недоступна, сравниваются текущие конфигурации.", file=sys.stderr)
        elif not found:
            parser.error("Варианту before нужен исходный коммит. Доступны --versions after als auto")
    sys.path.insert(0, str(ROOT))
    from scripts.demo_data import generate_demo

    with tempfile.TemporaryDirectory(prefix="i2i-comparison-") as directory:
        root = Path(directory)
        old = original_sources(root) if "before" in args.versions else None
        datasets = {}
        if args.history:
            datasets["input"] = args.history.resolve()
        else:
            if args.dataset in ("demo", "both"):
                datasets["demo"] = generate_demo(root / "demo") / "history.parquet"
            if args.dataset in ("large", "both"):
                datasets["large"] = root / "large.parquet"
                large_history(datasets["large"], seed=args.seed)
        times = args.cutoffs_us or [-3 * DAY, -2 * DAY, -DAY]
        output = {}
        for name, history in datasets.items():
            output[name] = {}
            reference = None
            for version in args.versions:
                options = {} if version == "before" else dict(
                    loss="auto" if version == "auto" else args.loss,
                    training_windows=args.training_windows,
                    als_quota=10 if version == "als" else 0,
                )
                result = evaluate(old if version == "before" else ROOT / "src",
                                  history, times, root, options)
                hashes = [r["sample_sha256"] for r in result]
                if reference is not None and hashes != reference:
                    raise ValueError("Разные запросы или цели в версиях")
                reference = hashes
                output[name][version] = {"options": options, "mean": average(result), "windows": result}
                print(f"{name} {version} complete", file=sys.stderr)
        print(json.dumps({"original_commit": ORIGINAL, "seed": args.seed, "results": output}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
