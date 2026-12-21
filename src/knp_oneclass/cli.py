import argparse
import json
from pathlib import Path

import numpy as np

from . import BACKEND_ALTAI, BACKEND_CPU, HybridSNN, OneClassSNN, PopulationSNN, load_model
from .model_selection import GridSearch, RandomSearch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="knp-oneclass", description="Обнаружение аномалий на KNP")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Обучить на нормальных образцах")
    train.add_argument(
        "--architecture", choices=["prototype", "population", "hybrid"], default="prototype"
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
    for cmd in (train, predict, search):
        cmd.add_argument("data", type=Path, help="Числовой CSV без заголовка и меток")
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("Выходной файл уже существует")
        x = np.loadtxt(args.data, delimiter=",", ndmin=2)
        if args.command == "search":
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
            estimator = HybridSNN(backend=args.backend)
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
            model: OneClassSNN | PopulationSNN | HybridSNN
            if args.architecture == "hybrid":
                model = HybridSNN()
            elif args.architecture == "population":
                model = PopulationSNN()
            else:
                model = OneClassSNN(activation_threshold="auto")
            model.fit(x)
            model.save(args.output)
        else:
            model = load_model(args.model)
            scores = model.decision_function(
                x, BACKEND_CPU if args.backend == "cpu" else BACKEND_ALTAI
            )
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
