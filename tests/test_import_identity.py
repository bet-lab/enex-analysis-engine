"""``tmhp.X`` and ``enex_analysis.tmhp.X`` are one module object, which pickles, reloads and spawns cleanly.

The canonical name is ``enex_analysis.tmhp.X``; ``tmhp.X`` is an alias. Every check
runs in a fresh isolated interpreter so import order and ``sys.modules`` state are
under the test's control.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SUBMODULES = ["subsystems", "constants", "dynamic_context", "calc_util"]


def run_fresh(code: str, cwd: Path, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh isolated interpreter and return the finished process."""
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        cwd=cwd,
        check=False,
        capture_output=True,
        input=stdin,
    )


def assert_ok(done: subprocess.CompletedProcess) -> None:
    """Fail with the child's output unless it exited with status 0."""
    assert done.returncode == 0, (done.stdout + done.stderr).decode(errors="replace")


@pytest.mark.parametrize("name", SUBMODULES)
def test_alias_first_then_canonical_gives_one_module_object(name, tmp_path):
    """Importing ``tmhp.X`` before ``enex_analysis.tmhp.X`` yields the same object with canonical metadata."""
    assert_ok(
        run_fresh(
            f"""
            import enex_analysis
            import tmhp.{name} as aliased
            import enex_analysis.tmhp.{name} as canonical
            assert aliased is canonical, (aliased.__name__, canonical.__name__)
            assert aliased.__name__ == aliased.__spec__.name == "enex_analysis.tmhp.{name}"
            assert aliased.__loader__ is aliased.__spec__.loader
            assert enex_analysis.tmhp.{name} is canonical
            """,
            tmp_path,
        )
    )


@pytest.mark.parametrize("name", SUBMODULES)
def test_canonical_first_then_alias_gives_one_module_object(name, tmp_path):
    """Importing ``enex_analysis.tmhp.X`` before ``tmhp.X`` yields the same object."""
    assert_ok(
        run_fresh(
            f"""
            import enex_analysis.tmhp.{name} as canonical
            import tmhp.{name} as aliased
            from tmhp import {name} as via_from
            assert aliased is canonical is via_from
            assert aliased.__name__ == aliased.__spec__.name == "enex_analysis.tmhp.{name}"
            assert aliased.__loader__ is aliased.__spec__.loader
            import sys, tmhp, enex_analysis
            assert tmhp is enex_analysis.tmhp is sys.modules["enex_analysis.tmhp"]
            assert tmhp.__name__ == tmhp.__spec__.name == "enex_analysis.tmhp"
            """,
            tmp_path,
        )
    )


def test_classes_from_either_name_pass_isinstance_checks(tmp_path):
    """An instance made through one name is an instance of the class reached through the other."""
    assert_ok(
        run_fresh(
            """
            import enex_analysis
            from tmhp.subsystems import PhotovoltaicSystem as Aliased
            from enex_analysis.tmhp.subsystems import PhotovoltaicSystem as Canonical
            assert Aliased is Canonical
            assert Aliased.__module__ == "enex_analysis.tmhp.subsystems"
            obj = object.__new__(Aliased)
            assert isinstance(obj, Canonical) and isinstance(obj, enex_analysis.tmhp.subsystems.PhotovoltaicSystem)
            """,
            tmp_path,
        )
    )


def test_vendored_source_is_not_put_on_sys_path(tmp_path):
    """A spawn child inherits ``sys.path``; the vendored ``src`` must not be on it to avoid a second ``tmhp``."""
    assert_ok(
        run_fresh(
            """
            import sys
            import enex_analysis, tmhp
            assert not [p for p in sys.path if p.replace("\\\\", "/").endswith("tmhp/src")], sys.path
            """,
            tmp_path,
        )
    )


def test_every_submodule_resolves_to_one_object(tmp_path):
    """No module of the vendored package has two identities under the two names."""
    assert_ok(
        run_fresh(
            """
            import importlib, pkgutil
            import enex_analysis, tmhp
            names = [m.name for m in pkgutil.iter_modules(tmhp.__path__)]
            assert len(names) > 10, names
            for name in names:
                aliased = importlib.import_module("tmhp." + name)
                canonical = importlib.import_module("enex_analysis.tmhp." + name)
                assert aliased is canonical, name
                assert canonical.__spec__.name == canonical.__name__ == "enex_analysis.tmhp." + name, name
            """,
            tmp_path,
        )
    )


def test_nested_subpackage_resolves_to_one_object(tmp_path):
    """A nested subpackage (synthetic: the pinned TMHP has none) aliases and relative-imports correctly."""
    nested = tmp_path / "extra" / "nested"
    nested.mkdir(parents=True)
    (nested / "__init__.py").write_text("from .leaf import LeafThing\n")
    (nested / "leaf.py").write_text("from .. import calc_util\n\nclass LeafThing:\n    cu = calc_util\n")
    assert_ok(
        run_fresh(
            f"""
            import importlib
            import enex_analysis
            enex_analysis.tmhp.__path__.append({str(tmp_path / "extra")!r})
            import tmhp.nested.leaf as aliased
            import enex_analysis.tmhp.nested.leaf as canonical
            assert aliased is canonical
            assert canonical.__name__ == canonical.__spec__.name == "enex_analysis.tmhp.nested.leaf"
            assert importlib.import_module("tmhp.nested") is enex_analysis.tmhp.nested
            assert canonical.LeafThing.cu is enex_analysis.tmhp.calc_util
            from tmhp.nested import LeafThing
            assert LeafThing is canonical.LeafThing
            """,
            tmp_path,
        )
    )


def test_unknown_submodule_still_raises_module_not_found(tmp_path):
    """The alias does not invent modules, under either name."""
    assert_ok(
        run_fresh(
            """
            import enex_analysis
            for name in ("enex_analysis.tmhp.does_not_exist", "tmhp.does_not_exist"):
                try:
                    __import__(name)
                except ModuleNotFoundError as exc:
                    assert "does_not_exist" in str(exc)
                else:
                    raise SystemExit(name + " unexpectedly imported")
            """,
            tmp_path,
        )
    )


def test_alias_loader_serves_code_source_and_package_flag_for_runpy(tmp_path):
    """``runpy.run_module("tmhp.X")`` and the loader's introspection work through the alias.

    The alias loader delegates ``get_code``, ``get_source`` and ``is_package``
    to the canonical module's loader, so tools that read a module's code (runpy,
    ``python -m`` after the package is imported, linecache) see the vendored
    source.
    """
    assert_ok(
        run_fresh(
            """
            import importlib.util, inspect, runpy, sys
            import enex_analysis
            assert "tmhp.calc_util" not in sys.modules
            spec = importlib.util.find_spec("tmhp.calc_util")
            canonical = importlib.util.find_spec("enex_analysis.tmhp.calc_util")
            assert spec.loader.get_source("tmhp.calc_util") == canonical.loader.get_source(
                "enex_analysis.tmhp.calc_util"
            )
            assert spec.loader.get_code("tmhp.calc_util").co_filename == canonical.origin
            assert spec.loader.is_package("tmhp.calc_util") is False
            assert importlib.util.find_spec("tmhp.subsystems").loader.is_package("tmhp.subsystems") is False
            namespace = runpy.run_module("tmhp.calc_util")
            assert namespace["C2K"](0.0) == 273.15
            import enex_analysis.tmhp.calc_util as cu
            assert sys.modules.get("tmhp.calc_util") in (None, cu)
            assert inspect.getsource(cu.C2K) == inspect.getsource(namespace["C2K"])
            """,
            tmp_path,
        )
    )


def test_collector_from_top_level_passes_the_wrapper_isinstance_checks(tmp_path):
    """Devices built through ``tmhp`` satisfy the checks in the ``eb_*`` modules."""
    assert_ok(
        run_fresh(
            """
            import enex_analysis.eb_stc_preheat as preheat
            import enex_analysis.eb_stc_tank as tank
            import enex_analysis.eb_pv_ess as pv_ess
            import enex_analysis.tmhp.subsystems as canonical
            from enex_analysis.solar_site import Site
            from tmhp.subsystems import PhotovoltaicSystem, SolarThermalCollector
            assert SolarThermalCollector is canonical.SolarThermalCollector
            assert PhotovoltaicSystem is pv_ess.PhotovoltaicSystem
            kw = dict(heater_capacity=3000.0, V_tank_full=0.2, T_sup_w_C=15.0, T_tank_w_lower_bound_C=50.0,
                      T_tank_w_upper_bound_C=60.0, T_tank_w_in_C=15.0, T_mix_w_out_C=40.0, dV_mix_w_out_max=1e-4,
                      site=Site(37.57, 126.98, 9.0), start_time='2026-06-21 12:00')
            assert isinstance(tank.EB_STC_tank(stc=SolarThermalCollector(), **kw).stc, SolarThermalCollector)
            assert isinstance(preheat.EB_STC_preheat(stc=SolarThermalCollector(), **kw).stc, SolarThermalCollector)
            assert isinstance(pv_ess.EB_PV_ESS(pv=PhotovoltaicSystem(), **kw).pv, PhotovoltaicSystem)
            """,
            tmp_path,
        )
    )


def test_preloaded_foreign_tmhp_is_left_alone_and_reported(tmp_path):
    """A different ``tmhp`` imported first is not replaced; the package keeps its own copy and warns."""
    package = tmp_path / "foreign" / "tmhp"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("MARK = 'foreign'\n")
    (package / "subsystems.py").write_text("MARK = 'foreign-sub'\n")
    assert_ok(
        run_fresh(
            f"""
            import sys, warnings
            sys.path.insert(0, {str(package.parent)!r})
            import tmhp
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                import enex_analysis
            messages = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
            assert any("distinct" in m for m in messages), messages
            assert sys.modules["tmhp"] is tmhp and tmhp.MARK == "foreign"
            assert enex_analysis.tmhp is not tmhp
            assert enex_analysis.tmhp.__name__ == "enex_analysis.tmhp"
            assert hasattr(enex_analysis.tmhp, "AirSourceHeatPumpBoiler")
            import tmhp.subsystems as foreign_sub
            assert foreign_sub.MARK == "foreign-sub"
            import enex_analysis.tmhp.subsystems as own_sub
            assert own_sub is not foreign_sub and hasattr(own_sub, "PhotovoltaicSystem")
            """,
            tmp_path,
        )
    )


@pytest.mark.parametrize("via", ["enex_analysis.tmhp.subsystems", "tmhp.subsystems"])
def test_pickled_class_loads_in_an_interpreter_that_never_imported_the_package(via, tmp_path):
    """``pickle.load`` alone (no prior ``import enex_analysis``) restores a class taken from either name."""
    done = run_fresh(
        f"""
        import pickle, sys
        import enex_analysis
        import {via} as module
        sys.stdout.buffer.write(pickle.dumps(module.PhotovoltaicSystem))
        """,
        tmp_path,
    )
    assert_ok(done)
    payload = done.stdout
    loaded = run_fresh(
        """
        import pickle, sys
        cls = pickle.load(sys.stdin.buffer)
        assert cls.__module__ == "enex_analysis.tmhp.subsystems", cls.__module__
        assert cls.__name__ == "PhotovoltaicSystem"
        """,
        tmp_path,
        stdin=payload,
    )
    assert_ok(loaded)
    assert b"enex_analysis.tmhp.subsystems" in payload


SPAWN_CASE = """
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        assert pool.submit(int, 1).result() == 1  # the worker exists before the package is imported
        import enex_analysis
        from tmhp.subsystems import PhotovoltaicSystem
        from enex_analysis.tmhp.subsystems import SolarThermalCollector
        assert pool.submit(str, PhotovoltaicSystem).result() == str(PhotovoltaicSystem)
        assert pool.submit(repr, SolarThermalCollector).result() == repr(SolarThermalCollector)
"""


def test_class_reaches_a_spawn_pool_started_before_the_package_import(tmp_path):
    """A ``spawn`` worker started before ``enex_analysis`` was imported can unpickle a vendored class."""
    script = tmp_path / "spawn_case.py"
    script.write_text(SPAWN_CASE)
    done = subprocess.run(
        [sys.executable, "-I", str(script)], cwd=tmp_path, check=False, capture_output=True, timeout=300
    )
    assert_ok(done)


@pytest.mark.parametrize("name", ["tmhp.subsystems", "enex_analysis.tmhp.subsystems"])
def test_reload_re_executes_the_source_under_either_name(name, tmp_path):
    """``importlib.reload`` re-runs the module: a clobbered attribute comes back, and both names stay one object."""
    assert_ok(
        run_fresh(
            f"""
            import importlib, sys
            import enex_analysis, tmhp.subsystems, enex_analysis.tmhp.subsystems
            import {name} as module
            module.PhotovoltaicSystem = None
            reloaded = importlib.reload(module)
            assert reloaded is module
            assert module.PhotovoltaicSystem is not None
            assert sys.modules["tmhp.subsystems"] is sys.modules["enex_analysis.tmhp.subsystems"] is module
            assert module.__spec__.name == module.__name__ == "enex_analysis.tmhp.subsystems"
            """,
            tmp_path,
        )
    )


def test_reload_of_the_package_roots_re_executes_them(tmp_path):
    """Reloading ``tmhp`` or ``enex_analysis.tmhp`` re-runs the vendored ``__init__``."""
    assert_ok(
        run_fresh(
            """
            import importlib
            import enex_analysis, tmhp
            for root in (tmhp, enex_analysis.tmhp):
                root.AirSourceHeatPumpBoiler = None
                assert importlib.reload(root) is tmhp is enex_analysis.tmhp
                assert tmhp.AirSourceHeatPumpBoiler is not None
            """,
            tmp_path,
        )
    )


def test_package_reload_keeps_one_finder_and_class_identity(tmp_path):
    """Reloading ``enex_analysis`` does not stack finders or change vendored class identity."""
    assert_ok(
        run_fresh(
            """
            import importlib, sys
            import enex_analysis
            from tmhp.subsystems import PhotovoltaicSystem as before
            length = len(sys.meta_path)
            for _ in range(3):
                importlib.reload(enex_analysis)
            assert len(sys.meta_path) == length, (length, sys.meta_path)
            marked = [f for f in sys.meta_path if getattr(f, "_enex_analysis_tmhp_finder", False)]
            assert len(marked) == 1, marked
            from tmhp.subsystems import PhotovoltaicSystem as after
            from enex_analysis.tmhp.subsystems import PhotovoltaicSystem as canonical
            assert before is after is canonical
            assert isinstance(object.__new__(before), canonical)
            """,
            tmp_path,
        )
    )
