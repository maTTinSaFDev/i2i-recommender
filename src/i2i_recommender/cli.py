from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Optional, Sequence

from .data import DataPaths, check_output_paths, validate_data
from .config import LOSSES, ModelConfig
from .evaluation import evaluate_temporal, evaluate_windows
from .pipeline import fit_pipeline
from .recommender import predict


def _positive_k(value: str) -> int:
    k = int(value)
    if k < 1:
        raise argparse.ArgumentTypeError("Число рекомендаций должно быть положительным")
    return k


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="i2i-recommender",
        description="Подбор похожих объявлений по действиям покупателей",
    )

    parser.add_argument("--debug", action="store_true", help="Показать стек вызовов при ошибке")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", aliases=["validate-data"], help="Проверить файлы и схемы")
    fit = commands.add_parser("fit", aliases=["train"], help="Построить индекс и обучить выбранную модель")
    predict_cmd = commands.add_parser("predict", help="Создать answer.csv с сохранённым ранжировщиком")
    run = commands.add_parser("run", help="Проверить данные, обучить модель и создать answer.csv")
    evaluate = commands.add_parser("evaluate", help="Оценить NDCG@10 и Recall@100 на истории")

    for cmd in (validate, fit, predict_cmd, run, evaluate):
        needed = "history.parquet" if cmd is evaluate else "catalog.parquet, history.parquet и requests.parquet"
        cmd.add_argument("--data-dir", type=Path, default=Path("data"), help=f"Папка с {needed}")
    for cmd in (fit, predict_cmd, run, evaluate):
        filename = "validation_model.duckdb" if cmd is evaluate else "model.duckdb"
        cmd.add_argument("--model-path", type=Path, default=Path("artifacts") / filename, help="Путь к модели DuckDB")
    for cmd in (fit, run, evaluate):
        cmd.add_argument(
            "--ranker",
            choices=("catboost", "baseline"),
            default="baseline",
            help="Метод сортировки. catboost учится на примерах, baseline использует ручные веса (по умолчанию).",
        )
        defaults = ModelConfig()
        cmd.add_argument("--training-windows", type=int, default=defaults.training_windows,
                         help="Сколько прошлых окон использовать для обучения CatBoost")
        cmd.add_argument("--loss", choices=(*LOSSES, "auto"), default=defaults.loss,
                         help="auto сравнивает четыре функции потерь на последнем учебном срезе")
        cmd.add_argument("--max-train-groups", type=int, default=defaults.max_train_groups)
        cmd.add_argument("--depth", type=int, default=defaults.depth)
        cmd.add_argument("--iterations", type=int, default=defaults.iterations)
        cmd.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
        cmd.add_argument("--early-stopping-rounds", type=int, default=defaults.early_stopping_rounds)
        cmd.add_argument("--max-anchor-age-hours", type=float, default=defaults.max_anchor_age_hours,
                         help="Фильтр возраста опор в исторических срезах, 0 без ограничения")
        cmd.add_argument("--candidate-limit", type=int, default=defaults.candidate_limit)
        for source in ("direct", "personal", "favorite", "revisit", "popular", "als"):
            cmd.add_argument(f"--{source}-quota", type=int, default=getattr(defaults, source + "_quota"))
    for cmd in (fit, run):
        cmd.add_argument(
            "--cutoff-us",
            type=int,
            help="Общий момент отсечения в мкс. По умолчанию 0. При положительных смещениях просмотров укажите явно.",
        )
    for cmd in (predict_cmd, run):
        cmd.add_argument("--output", type=Path, default=Path("output/answer.csv"), help="Путь к CSV с ответом")
        cmd.add_argument("--top-k", type=_positive_k, default=10, help="Размер выдачи, для отправки оставьте 10")

    predict_cmd.add_argument("--use-favorite", action="store_true", help="Сначала избранное, затем недавние действия")
    dates = evaluate.add_mutually_exclusive_group()
    dates.add_argument("--cutoff-us", type=int, help="Начало 24-часового окна оценки в мкс")
    dates.add_argument("--cutoffs-us", type=int, nargs="+", help="Несколько границ оценки через пробел")
    return parser


def _execute(args: argparse.Namespace) -> dict:
    paths = DataPaths.from_data_dir(args.data_dir)
    if args.command in ("validate", "validate-data"):
        return validate_data(paths)

    check_output_paths(paths, args.model_path, getattr(args, "output", None))
    config = ModelConfig(**{f.name: vars(args)[f.name] for f in fields(ModelConfig) if f.name in vars(args)})
    if args.command == "evaluate":
        validate_data(paths, history_only=True)
        common = dict(
            catalog_path=paths.catalog, history_path=paths.history, model_path=args.model_path,
            config=config, ranker=args.ranker,
        )
        if args.cutoffs_us:
            return evaluate_windows(cutoffs_us=args.cutoffs_us, **common)
        return evaluate_temporal(cutoff_us=args.cutoff_us, **common)

    validation = validate_data(paths)
    if args.command in ("fit", "train", "run"):
        training = fit_pipeline(
            catalog_path=paths.catalog,
            history_path=paths.history,
            requests_path=paths.requests,
            model_path=args.model_path,
            cutoff_us=args.cutoff_us,
            ranker=args.ranker,
            config=config,
        )
        if args.command != "run":
            return training

    prediction = predict(
        model_path=args.model_path,
        catalog_path=paths.catalog,
        history_path=paths.history,
        requests_path=paths.requests,
        output_path=args.output,
        top_k=args.top_k,
        use_favorite=getattr(args, 'use_favorite', False),
    )
    if args.command == "run":
        return {"validation": validation, "training": training, "prediction": prediction}
    return prediction


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = _execute(args)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except Exception as error:
        if args.debug:
            raise
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
