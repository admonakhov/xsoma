"""Modules that load at their first use. A start from stored programs never needs MuJoCo, MJX or Warp, whose imports take longer than the rest of it."""
import importlib


class Lazy:
    def __init__(self, name, then=None):
        self.__dict__.update(_name=name, _then=then, _module=None)

    def __getattr__(self, attr):
        if self._module is None:
            self.__dict__["_module"] = importlib.import_module(self._name)
            if self._then:
                self._then(self._module)
        return getattr(self._module, attr)
