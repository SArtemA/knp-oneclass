from inspect import signature


class Detector:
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
