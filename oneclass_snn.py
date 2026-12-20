"""Совместимость для старых примеров. Установите пакет перед запуском."""

from knp_oneclass import BACKEND_ALTAI, BACKEND_CPU, OneClassSNN
from knp_oneclass.oneclass_snn import demo

__all__ = ["OneClassSNN", "BACKEND_CPU", "BACKEND_ALTAI"]
if __name__ == "__main__":
    raise SystemExit(demo())
