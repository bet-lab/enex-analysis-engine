"""``tmhp.X`` and ``enex_analysis.tmhp.X`` are the same module object, in either import order."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SUBMODULES = ["subsystems", "constants", "dynamic_context", "calc_util"]


def run_fresh(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh isolated interpreter and return the finished process."""
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(code)],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("name", SUBMODULES)
def test_alias_first_then_top_level_gives_one_module_object(name, tmp_path):
    """Importing ``enex_analysis.tmhp.X`` before ``tmhp.X`` yields the same object."""
    done = run_fresh(
        f"""
        import enex_analysis
        import enex_analysis.tmhp.{name} as aliased
        import tmhp.{name} as canonical
        assert aliased is canonical, (aliased.__name__, canonical.__name__)
        assert aliased.__name__ == "tmhp.{name}"
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("name", SUBMODULES)
def test_top_level_first_then_alias_gives_one_module_object(name, tmp_path):
    """Importing ``tmhp.X`` before ``enex_analysis.tmhp.X`` yields the same object."""
    done = run_fresh(
        f"""
        import enex_analysis
        import tmhp.{name} as canonical
        import enex_analysis.tmhp.{name} as aliased
        assert aliased is canonical, (aliased.__name__, canonical.__name__)
        from enex_analysis.tmhp import {name} as via_from
        assert via_from is canonical
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_top_level_import_before_the_package_still_works(tmp_path):
    """With the vendored source already on ``sys.path``, ``import tmhp`` first is unaffected."""
    done = run_fresh(
        """
        import importlib.util, pathlib, sys
        spec = importlib.util.find_spec("enex_analysis")
        src = pathlib.Path(spec.origin).parent / "tmhp" / "src"
        sys.path.insert(0, str(src))
        import tmhp.subsystems as canonical
        import enex_analysis.tmhp.subsystems as aliased
        assert aliased is canonical
        import enex_analysis
        assert enex_analysis.tmhp is sys.modules["tmhp"]
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_every_submodule_resolves_to_one_object(tmp_path):
    """No module of the vendored package has two identities under the two names."""
    done = run_fresh(
        """
        import importlib, pkgutil
        import enex_analysis, tmhp
        names = [m.name for m in pkgutil.iter_modules(tmhp.__path__)]
        assert len(names) > 10, names
        for name in names:
            canonical = importlib.import_module("tmhp." + name)
            aliased = importlib.import_module("enex_analysis.tmhp." + name)
            assert aliased is canonical, name
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_unknown_submodule_still_raises_module_not_found(tmp_path):
    """The alias does not invent modules."""
    done = run_fresh(
        """
        import enex_analysis
        try:
            import enex_analysis.tmhp.does_not_exist
        except ModuleNotFoundError as exc:
            assert "does_not_exist" in str(exc)
        else:
            raise SystemExit("import unexpectedly succeeded")
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_collector_from_top_level_passes_the_wrapper_isinstance_checks(tmp_path):
    """A collector built through ``tmhp`` satisfies the checks in the ``eb_*`` modules."""
    done = run_fresh(
        """
        import enex_analysis.eb_stc_preheat as preheat
        import enex_analysis.eb_stc_tank as tank
        import enex_analysis.eb_pv_ess as pv_ess
        from tmhp.subsystems import PhotovoltaicSystem, SolarThermalCollector
        assert SolarThermalCollector is tank.SolarThermalCollector is preheat.SolarThermalCollector
        assert PhotovoltaicSystem is pv_ess.PhotovoltaicSystem
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_preloaded_foreign_tmhp_is_reported(tmp_path):
    """A different ``tmhp`` already imported before ``enex_analysis`` triggers a warning, not silence."""
    package = tmp_path / "foreign" / "tmhp"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("MARK = 'foreign'\n")
    done = run_fresh(
        f"""
        import sys, warnings
        sys.path.insert(0, {str(package.parent)!r})
        import tmhp
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import enex_analysis
        assert any(issubclass(w.category, RuntimeWarning) and "vendored" in str(w.message) for w in caught), caught
        assert enex_analysis.tmhp.MARK == "foreign"
        """,
        tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr
