"""stdlib 测试运行器：本机无 pytest 时模拟其 fixture 与 pytest.raises 语义。"""

import importlib.util
import sys
import tempfile
import traceback
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORKSPACE / "src"))

import pytest_shim  # noqa: E402,F401  (installs fake pytest module)

from lightbooking.engine import ROOT as PKG_ROOT  # noqa: E402
from lightbooking.lighting_holds.service import sample  # noqa: E402

ORIGINAL = sample(PKG_ROOT)


def make_packet():
    return deepcopy(ORIGINAL)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_fixtures(module):
    synthetic_packet, synthetic_live = None, None
    learning_cache = {}

    def packet():
        return make_packet()

    def report():
        from lightbooking.engine import plan

        return plan(deepcopy(ORIGINAL))

    def synthetic():
        nonlocal synthetic_packet, synthetic_live
        if synthetic_packet is None:
            builder = load_module("retest_builders", ROOT / "retest_builders.py")
            synthetic_packet, synthetic_live = builder.build_synthetic_packet()
        return synthetic_packet, synthetic_live

    def observation():
        from lightbooking.settings import FIELD_BOUNDS, GROUPS

        return {
            "case_id": "QA-HD",
            "group": GROUPS[0],
            "day": 22,
            "arrived": 22,
            "revision": 1,
            "clock": 32,
            "measurements": {
                key: (0 if (lo, hi) == (0, 1) else (lo + hi) / 2)
                for key, (lo, hi) in FIELD_BOUNDS.items()
            },
        }

    def learning():
        # 对应 tests/conftest.py 的 session 级 learning fixture。
        if not learning_cache:
            from lightbooking.booking_signals.service import encode, learn_bank
            from lightbooking.lighting_holds.service import known_labels, stage
            from lightbooking.rental_hist_bayes.service import fit
            from lightbooking.settings import DEFAULT_DAY
            from lightbooking.shoot_holdout.service import split

            book = stage(deepcopy(ORIGINAL), DEFAULT_DAY)
            boundary = split(DEFAULT_DAY)
            historical = stage(deepcopy(ORIGINAL), boundary.train_before - 1)
            bank = learn_bank(historical.observations, boundary.train_before)
            signals = [encode(row, bank) for row in book.observations]
            history = [encode(row, bank) for row in historical.observations]
            model = fit(
                history, known_labels(historical, boundary.train_before - 1)
            )
            learning_cache["value"] = (
                book,
                boundary,
                bank,
                signals,
                history,
                model,
            )
        return learning_cache["value"]

    return {
        "packet": packet,
        "report": report,
        "synthetic": synthetic,
        "observation": observation,
        "learning": learning,
        "original": lambda: ORIGINAL,
        "tmp_path": None,  # 函数级临时目录，在主循环里单独构造。
    }


def main(targets):
    failures = 0
    passed = 0
    skipped_modules = []
    for path in sorted((ROOT).glob("test_*.py")):
        if targets and path.stem not in targets:
            continue
        try:
            module = load_module(f"run_{path.stem}", path)
        except ModuleNotFoundError as exc:
            # 本机未安装的可选依赖（如 fastapi/httpx）对应集成测试，跳过。
            skipped_modules.append((path.stem, str(exc)))
            continue
        fixtures = build_fixtures(module)
        function_scoped = {"packet", "observation", "tmp_path"}
        per_module_cache = {}
        tests = [
            (name, obj)
            for name, obj in vars(module).items()
            if name.startswith("test_") and callable(obj)
        ]
        for name, test in tests:
            kwargs = {}
            tmp_holder = None
            for arg in test.__code__.co_varnames[: test.__code__.co_argcount]:
                if arg == "tmp_path":
                    tmp_holder = pytest_shim._TmpPath()
                    kwargs[arg] = tmp_holder.path
                elif arg in fixtures:
                    if arg in function_scoped:
                        kwargs[arg] = fixtures[arg]()
                    else:
                        if arg not in per_module_cache:
                            per_module_cache[arg] = fixtures[arg]()
                        kwargs[arg] = per_module_cache[arg]
            try:
                test(**kwargs)
                passed += 1
                print(f"PASS {path.stem}::{name}")
            except Exception:  # noqa: BLE001
                failures += 1
                print(f"FAIL {path.stem}::{name}")
                traceback.print_exc()
            finally:
                if tmp_holder is not None:
                    tmp_holder.cleanup()
    for name, reason in skipped_modules:
        print(f"SKIP {name}（缺少可选依赖：{reason}）")
    print(f"\n{passed} passed, {failures} failed, {len(skipped_modules)} modules skipped")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))
