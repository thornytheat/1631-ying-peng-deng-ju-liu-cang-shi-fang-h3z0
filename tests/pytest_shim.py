"""极简 pytest 替身：仅实现测试套件用到的 raises/mark/fixture/approx 接口。"""

import math
import re
import sys
import tempfile
import types
from pathlib import Path


class _Raises:
    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            raise AssertionError(f"预期抛出 {self.expected.__name__}，但未抛出")
        if not issubclass(exc_type, self.expected):
            return False
        if self.match is not None and not re.search(self.match, str(exc)):
            raise AssertionError(f"异常信息 {str(exc)!r} 不匹配 {self.match!r}")
        return True


class _Approx:
    def __init__(self, expected, rel=1e-6, abs=1e-12):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def __eq__(self, other):
        return math.isclose(other, self.expected, rel_tol=self.rel, abs_tol=self.abs)

    def __repr__(self):
        return f"approx({self.expected!r})"


class _Mark:
    def __getattr__(self, name):
        def decorator(obj=None, *args, **kwargs):
            if obj is None:
                return lambda inner: inner
            return obj

        return decorator


class _TmpPath:
    """每个测试函数获得独立临时目录，模拟 pytest 的 tmp_path。"""

    def __init__(self):
        self._dir = tempfile.TemporaryDirectory(prefix="pytest-shim-")

    @property
    def path(self) -> Path:
        return Path(self._dir.name)

    def cleanup(self):
        self._dir.cleanup()


class _Pytest(types.ModuleType):
    raises = staticmethod(lambda expected, match=None: _Raises(expected, match))
    mark = _Mark()

    @staticmethod
    def approx(expected, rel=1e-6, abs=1e-12):
        return _Approx(expected, rel=rel, abs=abs)

    @staticmethod
    def fixture(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def decorator(obj):
            return obj

        return decorator


sys.modules.setdefault("pytest", _Pytest("pytest"))
