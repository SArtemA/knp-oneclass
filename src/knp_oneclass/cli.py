import argparse
from pathlib import Path

import numpy as np

from . import BACKEND_ALTAI, BACKEND_CPU, OneClassSNN, PopulationSNN, load_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="knp-oneclass", description="Обнаружение аномалий на KNP")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Обучить на нормальных образцах")
    train.add_argument("--architecture", choices=["prototype", "population"], default="prototype")
    predict = sub.add_parser("predict", help="Получить метки и числа спайков")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--backend", choices=["altai", "cpu"], default="altai")
    for cmd in (train, predict):
        cmd.add_argument("data", type=Path, help="Числовой CSV без заголовка и меток")
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("Выходной файл уже существует")
        x = np.loadtxt(args.data, delimiter=",", ndmin=2)
        if args.command == "train":
            if args.output.suffix != ".npz":
                raise ValueError("Укажите файл .npz")
            model: OneClassSNN | PopulationSNN
            model = (
                PopulationSNN()
                if args.architecture == "population"
                else OneClassSNN(activation_threshold="auto")
            )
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
    except (ValueError, OSError, RuntimeError, KeyError) as e:
        parser.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
