"""Реестр доверенных локальных классов. Импортов из конфигурации нет."""

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from .automl import TYPES, AutoML
from .base import Detector

_models: dict[str, Any] = dict(TYPES)


def register_model(name: str, cls: type[Detector]) -> None:
    if (
        not re.fullmatch(r"[a-z][a-z0-9_]*", name)
        or name in _models
        or not issubclass(cls, Detector)
        or not callable(getattr(cls, "load", None))
    ):
        raise ValueError("Нужно уникальное имя и класс Detector с load")
    _models[name] = cls


def _lookup(name):
    if not isinstance(name, str) or name not in _models:
        raise ValueError("Неизвестная архитектура или формат модели")
    return _models[name]


def create_model(architecture="prototype", **params):
    cls = _lookup(architecture)
    if architecture == "prototype":
        params.setdefault("activation_threshold", "auto")
    if params.get("missing", "raise") not in ("raise", "median") or params.get(
        "backend", "altai"
    ) not in ("altai", "cpu"):
        raise ValueError("Проверьте missing и backend")
    try:
        return cls(**params)
    except TypeError as exc:
        raise ValueError(f"Параметры {architecture}: {exc}") from exc


def load_model(path: str | Path):
    if Path(path).suffix == ".knpmodel":
        from .portable import load_portable

        return load_portable(path)
    with np.load(path, allow_pickle=False) as archive:
        kind = str(archive.get("kind", "prototype"))
    return _lookup(kind).load(path)


def read_config(path: str | Path) -> dict[str, dict[str, Any]]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix == ".toml":
        cfg = tomllib.loads(text)
    elif source.suffix == ".json":
        cfg = json.loads(text)
    else:
        raise ValueError("Конфигурация: .toml или .json")
    if (
        not isinstance(cfg, dict)
        or not cfg
        or cfg.keys() - {"model", "automl"}
        or not all(isinstance(v, dict) for v in cfg.values())
    ):
        raise ValueError("Ожидаются секции model и/или automl")
    if "model" in cfg:
        create_model(**cfg["model"])
    if "automl" in cfg:
        try:
            AutoML(**cfg["automl"]).validate()
        except TypeError as exc:
            raise ValueError("Проверьте секцию automl") from exc
    return cfg
