"""enex_analysis package.

The shared thermodynamic/heat-pump physics models live in the vendored
``tmhp`` git submodule, which uses a ``src`` layout
(``tmhp/src/tmhp/*.py``).  The package is importable both as the top-level
``tmhp`` (the convention used by the docs/scripts) and as the
``enex_analysis.tmhp`` subpackage, so internal modules can keep using
``from .tmhp.X import ...``.

Both names refer to the *same* module objects: ``enex_analysis.tmhp.X`` is
resolved by a small import hook that returns ``tmhp.X`` itself instead of
loading the file a second time. ``isinstance`` checks and class identity
therefore hold whichever path a caller used, in either import order.
"""

import importlib as _importlib
import importlib.abc as _abc
import importlib.machinery as _machinery
import importlib.util as _util
import sys as _sys
import warnings as _warnings
from pathlib import Path as _Path

_ALIAS_ROOT = __name__ + ".tmhp"
_CANONICAL_ROOT = "tmhp"


class _AliasLoader(_abc.Loader):
    """Loader that hands back an already-importable canonical module unchanged."""

    def __init__(self, canonical: str) -> None:
        """Remember the canonical module name this alias stands for."""
        self._canonical = canonical

    def create_module(self, spec):
        """Import and return the canonical module so both names share one object."""
        return _importlib.import_module(self._canonical)

    def exec_module(self, module) -> None:
        """Do nothing: the canonical module is already executed."""


class _TmhpAliasFinder(_abc.MetaPathFinder):
    """Resolve ``enex_analysis.tmhp.<sub>`` to the module ``tmhp.<sub>``."""

    def find_spec(self, fullname, path=None, target=None):
        """Return an alias spec for ``enex_analysis.tmhp.*`` names, else ``None``.

        Returns ``None`` (so the import fails normally with
        ``ModuleNotFoundError``) when ``tmhp.<sub>`` does not exist.
        """
        prefix = _ALIAS_ROOT + "."
        if not fullname.startswith(prefix):
            return None
        canonical = _CANONICAL_ROOT + "." + fullname[len(prefix) :]
        try:
            real = _util.find_spec(canonical)
        except (ImportError, ValueError):
            return None
        if real is None:
            return None
        return _machinery.ModuleSpec(
            fullname,
            _AliasLoader(canonical),
            origin=real.origin,
            is_package=real.submodule_search_locations is not None,
        )


_tmhp_src = _Path(__file__).resolve().parent / "tmhp" / "src"
if _tmhp_src.is_dir() and str(_tmhp_src) not in _sys.path:
    _sys.path.insert(0, str(_tmhp_src))

import tmhp as _tmhp  # noqa: E402

if not any(isinstance(_f, _TmhpAliasFinder) for _f in _sys.meta_path):
    _sys.meta_path.insert(0, _TmhpAliasFinder())

_sys.modules[_ALIAS_ROOT] = _tmhp
# Also bind as a real attribute so ``enex_analysis.tmhp`` resolves via
# attribute access (e.g. ``enex_analysis.tmhp.calc_util``), not only via
# the import machinery's sys.modules lookup.
tmhp = _tmhp

_vendored = _tmhp_src / "tmhp"
if _vendored.is_dir() and _Path(_tmhp.__file__ or "").resolve().parent != _vendored.resolve():
    _warnings.warn(
        f"enex_analysis uses the already-imported 'tmhp' at {_Path(_tmhp.__file__ or '').resolve().parent}, "
        f"not the vendored copy at {_vendored}. Import enex_analysis before any other tmhp to use the vendored "
        "version.",
        RuntimeWarning,
        stacklevel=2,
    )

# ``_importlib``, ``_util`` and ``_machinery`` stay bound: the import hook uses them at import time.
del _abc, _sys, _warnings, _Path, _tmhp_src, _tmhp, _vendored
