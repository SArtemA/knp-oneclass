from inspect import signature

from .training import training_backend


class Detector:
    device: str
    batch_size: int

    def _training(self):
        engine = training_backend(self.device, self.batch_size)
        self.device_ = getattr(engine, "device", "numpy")
        return engine

    def _resolve(self, backend):
        if backend == "torch":
            return training_backend(
                "cpu" if self.device == "numpy" else self.device, self.batch_size
            )
        return backend

    def export(self, path, *, metadata=None):
        from .portable import export_model

        export_model(self, path, metadata=metadata)

    def get_params(self, deep=True):
        return {name: getattr(self, name) for name in signature(type(self)).parameters}

    def reset(self):
        """Сбросить обученное состояние, сохранив гиперпараметры."""
        return self.set_params()

    def set_params(self, **params):
        current = self.get_params()
        if params.keys() - current.keys():
            raise ValueError("Неизвестный гиперпараметр")
        fresh = type(self)(**(current | params))
        self.__dict__.clear()
        self.__dict__.update(vars(fresh))
        return self

    def decision_function(self, x, backend):
        raise NotImplementedError

    def score_samples(self, x, **kwargs):
        return self.decision_function(x, **kwargs)
