import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from . import HybridSNN, PopulationSNN, load_model
from .automl import AutoML
from .backends import KNPBackend
from .model_selection import GridSearch, RandomSearch
from .registry import create_model, read_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="knp-oneclass", description="Обнаружение аномалий на KNP")
    try:
        release = version("knp-oneclass")
    except PackageNotFoundError:
        release = "source"
    parser.add_argument("--version", action="version", version=release)
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Проверить запуск контрольной сети KNP")
    doctor.add_argument("--backend", choices=["altai", "cpu"], default="altai")
    train = sub.add_parser("train", help="Обучить на нормальных образцах")
    train.add_argument(
        "--architecture", choices=["prototype", "population", "hybrid"], default=None
    )
    predict = sub.add_parser("predict", help="Получить метки и числа спайков")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--backend", choices=["altai", "cpu"], default="altai")
    search = sub.add_parser("search", help="Подбор V3 с кросс-валидацией")
    search.add_argument("--labels", type=Path, help="Отдельный столбец (+1 норма, -1 аномалия)")
    search.add_argument("--cv", type=int, default=3)
    search.add_argument("--grid", required=True, help="JSON-объект с массивами параметров")
    search.add_argument("--n-iter", type=int, help="Случайный поиск вместо полного")
    search.add_argument("--backend", choices=["cpu", "altai"], default="altai")
    calibrate = sub.add_parser("calibrate", help="Настроить порог V2/V3 на отдельной валидации")
    calibrate.add_argument("--model", type=Path, required=True)
    group = calibrate.add_mutually_exclusive_group()
    group.add_argument("--labels", type=Path)
    group.add_argument("--target-fpr", type=float, default=0.1)
    auto = sub.add_parser("automl", help="Поиск архитектуры и параметров на KNP")
    auto.add_argument("--calibration", type=Path, required=True)
    auto.add_argument("--validation", type=Path, required=True)
    auto.add_argument("--cal-labels", type=Path)
    auto.add_argument("--val-labels", type=Path)
    auto.add_argument("--target-fpr", type=float)
    auto.add_argument("--jobs", type=int, choices=[1, 2])
    auto.add_argument("--n-iter", type=int)
    for cmd in (train, auto):
        cmd.add_argument("--config", type=Path, help="Конфигурация TOML или JSON")
    for cmd in (train, search, auto):
        cmd.add_argument(
            "--missing", choices=["raise", "median"], default="raise" if cmd is search else None
        )
    for cmd in (train, predict, search, calibrate, auto):
        cmd.add_argument("data", type=Path, help="Числовой CSV без заголовка и меток")
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            report = KNPBackend(args.backend).doctor()
            print(json.dumps(report, ensure_ascii=False))
            return 0 if report["ok"] else 1
        params = {}
        if getattr(args, "config", None):
            section = "model" if args.command == "train" else "automl"
            cfg = read_config(args.config)
            if section not in cfg:
                raise ValueError("Нет секции " + section)
            params = cfg[section].copy()
        if args.output.exists():
            raise ValueError("Выходной файл уже существует")

        def number(value):
            return np.nan if value.strip().lower() in ("", "na", "nan") else float(value)

        x = np.loadtxt(args.data, delimiter=",", ndmin=2, encoding="utf-8", converters=number)
        if args.command == "automl":
            if args.output.suffix != ".npz":
                raise ValueError("Укажите файл .npz")

            def matrix(path):
                return np.loadtxt(path, delimiter=",", ndmin=2, encoding="utf-8", converters=number)

            def labels_for(path):
                return np.loadtxt(path, delimiter=",", ndmin=1) if path else None

            for key, value in [
                ("n_iter", args.n_iter),
                ("n_jobs", args.jobs),
                ("missing", args.missing),
                ("target_fpr", args.target_fpr),
            ]:
                if value is not None:
                    params[key] = value
            opt = AutoML(**params)
            opt.fit(
                x,
                matrix(args.calibration),
                matrix(args.validation),
                labels_for(args.cal_labels),
                labels_for(args.val_labels),
            )
            opt.best_estimator_.save(args.output)
            print(
                json.dumps(
                    dict(
                        scoring="balanced_accuracy" if args.cal_labels else "normal_calibration",
                        best_params=opt.best_params_,
                        best_score=opt.best_score_,
                        results=opt.results_,
                    ),
                    ensure_ascii=False,
                )
            )
        elif args.command == "calibrate":
            candidate = load_model(args.model)
            if (
                not isinstance(candidate, (PopulationSNN, HybridSNN))
                or args.output.suffix != ".npz"
            ):
                raise ValueError("Нужна модель V2/V3 и файл .npz")
            y = np.loadtxt(args.labels, delimiter=",", ndmin=1) if args.labels else None
            candidate.calibrate(x, y, target_fpr=args.target_fpr).save(args.output)
        elif args.command == "search":
            if args.output.suffix != ".npz":
                raise ValueError("Укажите файл .npz")
            grid = json.loads(args.grid)
            if (
                not isinstance(grid, dict)
                or not all(isinstance(v, list) for v in grid.values())
                or "backend" in grid
            ):
                raise ValueError("Укажите объект JSON с массивами без backend")
            labels = np.loadtxt(args.labels, delimiter=",", ndmin=1) if args.labels else None
            scoring = "balanced_accuracy" if labels is not None else "normal_calibration"
            estimator = HybridSNN(backend=args.backend, missing=args.missing)
            selection = (
                GridSearch(estimator, grid, cv=args.cv, scoring=scoring)
                if args.n_iter is None
                else RandomSearch(estimator, grid, cv=args.cv, scoring=scoring, n_iter=args.n_iter)
            )
            selection.fit(x, labels)
            selection.best_estimator_.save(args.output)
            print(
                json.dumps(
                    dict(
                        scoring=scoring,
                        best_params=selection.best_params_,
                        best_score=selection.best_score_,
                        results=selection.cv_results_,
                    )
                )
            )
        elif args.command == "train":
            if args.output.suffix != ".npz":
                raise ValueError("Укажите файл .npz")
            if args.architecture:
                params["architecture"] = args.architecture
            if args.missing:
                params["missing"] = args.missing
            if (
                params.get("architecture", "prototype") == "prototype"
                and params.get("missing") == "raise"
            ):
                params.pop("missing")
            model = create_model(**params)
            model.fit(x)
            model.save(args.output)
        else:
            model = load_model(args.model)
            scores = KNPBackend(args.backend).score(model, x)
            pred = np.where(scores >= model.threshold_, 1, -1)
            np.savetxt(
                args.output,
                np.c_[pred, scores],
                delimiter=",",
                fmt="%d",
                header="label,score",
                comments="",
            )
    except (ValueError, TypeError, OSError, RuntimeError, KeyError) as e:
        parser.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
