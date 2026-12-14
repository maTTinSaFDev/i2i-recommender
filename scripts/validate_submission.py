import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import submit
from i2i_recommender.config import DAY_US
from i2i_recommender.metrics import evaluate_rankings


def validation_targets(con):
    # Цели, пропущенные на этапе поиска кандидатов, тоже входят в знаменатель.
    rows = con.sql("""
        SELECT q.request_id, list(DISTINCT t.item_id)
        FROM queries q JOIN targets t USING(user_id)
        JOIN items i ON i.item_id=t.item_id AND i.microcat_id=q.microcat_id
                    AND i.region_id=q.region_id
        WHERE t.item_id <> q.anchor_item_id
        GROUP BY q.request_id
    """).fetchall()
    return {key: set(items) for key, items in rows}


def validate(data_dir, work):
    fit, holdout = work / "fit", work / "holdout"
    submit.build_snapshot(data_dir, fit, -2 * DAY_US)
    with submit.connection(data_dir, fit) as con:
        submit.train(con, fit, -2 * DAY_US)

    submit.build_snapshot(data_dir, holdout, -DAY_US)
    with submit.connection(data_dir, holdout) as con:
        submit.tables(con, holdout)
        submit.load_features(con, holdout, "fit")
        con.read_parquet(str(holdout / "queries.parquet")).create_view("queries")
        candidates = {}
        predictions = submit.rank_queries(
            con, fit / "submission.cbm", "holdout", -DAY_US, candidate_lists=candidates
        )
        con.read_parquet(str(holdout / "targets.parquet")).create_view("targets")
        labels = validation_targets(con)
        if not labels or labels.keys() != predictions.keys():
            raise ValueError("Для каждого проверочного запроса нужна хотя бы одна допустимая цель")
        report = evaluate_rankings(predictions, labels, candidates=candidates)
        report["targets"] = sum(len(items) for items in labels.values())
        report["pools_over_100"] = sum(len(items) > 100 for items in candidates.values())
        report["users"] = con.sql("SELECT count(DISTINCT user_id) FROM queries").fetchone()[0]
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверить ранжирование на последних сутках истории")
    parser.add_argument("--data-dir", type=Path, default=submit.ROOT / "data")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="i2i-validation-") as directory:
        print(json.dumps(validate(args.data_dir, Path(directory)), indent=2))
