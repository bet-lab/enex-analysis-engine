"""enex_analysis package.

The shared thermodynamic/heat-pump physics models live in the vendored
``tmhp`` git submodule, which uses a ``src`` layout
(``tmhp/src/tmhp/*.py``).

The vendored package is loaded once, under its canonical name
``enex_analysis.tmhp``; its submodules are found through that package's
``__path__``. Classes therefore carry ``__module__ == "enex_analysis.tmhp.<sub>"``,
so a pickled class can be restored by any interpreter that can import
``enex_analysis`` (including a fresh ``spawn`` worker), without the vendored
source on ``sys.path``.

The top-level name ``tmhp`` (the convention used by the docs and scripts) is an
alias served by a small import hook: ``import tmhp.X`` returns the module object
``enex_analysis.tmhp.X`` itself, so ``isinstance`` checks and class identity hold
whichever name a caller used, in either import order. ``importlib.reload`` of
either name re-executes the canonical module's source.

If a different ``tmhp`` was imported before ``enex_analysis``, that entry is left
untouched; ``enex_analysis`` keeps its vendored copy and warns that the classes of
the two copies are distinct.
"""

import importlib as _importlib
import importlib.abc as _abc
import importlib.machinery as _machinery
import importlib.util as _util
import sys as _sys
import warnings as _warnings
from pathlib import Path as _Path

_CANONICAL_ROOT = __name__ + ".tmhp"
_ALIAS_ROOT = "tmhp"
_VENDORED_DIR = _Path(__file__).resolve().parent / "tmhp" / "src" / "tmhp"
# Marker attribute: a finder carrying it was installed by (some execution of)
# this module. Matching on the attribute rather than the class keeps exactly one
# finder on ``sys.meta_path`` across ``importlib.reload(enex_analysis)``.
_FINDER_MARK = "_enex_analysis_tmhp_finder"


class _AliasLoader(_abc.Loader):
    """Loader for a ``tmhp.*`` alias: hands back the canonical module object."""

    def __init__(self, canonical: str) -> None:
        """Remember the canonical module name this alias stands for."""
        self._canonical = canonical
        self._canonical_spec = None

    def create_module(self, spec):
        """Import and return the canonical module so both names share one object."""
        module = _importlib.import_module(self._canonical)
        self._canonical_spec = module.__spec__
        return module

    def exec_module(self, module) -> None:
        """Restore the canonical ``__spec__`` that the import system just replaced.

        ``importlib`` assigns the alias spec to the returned module before calling
        this method. Putting the canonical spec back keeps ``__name__``,
        ``__spec__`` and ``__loader__`` consistent and lets ``importlib.reload``
        find and re-execute the real source. Nothing else is executed: the
        canonical module already ran.
        """
        if self._canonical_spec is not None:
            module.__spec__ = self._canonical_spec

    def _canonical_loader(self):
        """Return the loader of the canonical module (found, not imported).

        Raises ``ImportError`` if the canonical module cannot be found or its
        loader cannot read code.
        """
        spec = _util.find_spec(self._canonical)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot find the module {self._canonical!r} behind the alias", name=self._canonical)
        return spec.loader

    def get_code(self, fullname):
        """Return the canonical module's code object, so ``runpy`` can run ``tmhp.X``."""
        return self._canonical_loader().get_code(self._canonical)

    def get_source(self, fullname):
        """Return the canonical module's source text."""
        return self._canonical_loader().get_source(self._canonical)

    def is_package(self, fullname):
        """Return whether the canonical module is a package."""
        return self._canonical_loader().is_package(self._canonical)


class _TmhpFinder(_abc.MetaPathFinder):
    """Load ``enex_analysis.tmhp`` from the vendored source and alias ``tmhp.*`` to it."""

    _enex_analysis_tmhp_finder = True

    def find_spec(self, fullname, path=None, target=None):
        """Return a spec for ``enex_analysis.tmhp`` or a ``tmhp``/``tmhp.*`` alias, else ``None``.

        ``enex_analysis.tmhp`` is loaded from ``tmhp/src/tmhp/__init__.py`` as a
        regular package; its submodules are left to the normal path finder.
        ``tmhp.<sub>`` is aliased only while ``sys.modules["tmhp"]`` is the
        vendored package, so a foreign ``tmhp`` imported earlier keeps its own
        submodules. ``None`` (so the import fails normally with
        ``ModuleNotFoundError``) when the canonical module does not exist.
        """
        if fullname == _CANONICAL_ROOT:
            init = _VENDORED_DIR / "__init__.py"
            if not init.is_file():
                return None
            return _util.spec_from_file_location(fullname, str(init), submodule_search_locations=[str(_VENDORED_DIR)])
        if fullname != _ALIAS_ROOT and not fullname.startswith(_ALIAS_ROOT + "."):
            return None
        if fullname != _ALIAS_ROOT:
            canonical_root = _sys.modules.get(_CANONICAL_ROOT)
            if canonical_root is None or _sys.modules.get(_ALIAS_ROOT) is not canonical_root:
                return None
        canonical = _CANONICAL_ROOT + fullname[len(_ALIAS_ROOT) :]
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


def _install_finder() -> None:
    """Put one ``_TmhpFinder`` at the front of ``sys.meta_path``, replacing earlier ones."""
    position = next((i for i, f in enumerate(_sys.meta_path) if getattr(f, _FINDER_MARK, False)), 0)
    _sys.meta_path[:] = [f for f in _sys.meta_path if not getattr(f, _FINDER_MARK, False)]
    _sys.meta_path.insert(position, _TmhpFinder())


_install_finder()

_preloaded = _sys.modules.get(_ALIAS_ROOT)
tmhp = _importlib.import_module(_CANONICAL_ROOT)

if _preloaded is not None and _preloaded is not tmhp:
    _warnings.warn(
        f"A different 'tmhp' ({getattr(_preloaded, '__file__', None) or _preloaded!r}) was imported before "
        f"enex_analysis. enex_analysis keeps using its vendored copy ({_VENDORED_DIR}) as "
        f"'{_CANONICAL_ROOT}', so classes from the two copies are distinct and isinstance checks between them "
        "fail. Import enex_analysis before 'tmhp' to use a single copy.",
        RuntimeWarning,
        stacklevel=2,
    )

# The import hook reads ``_importlib``, ``_machinery``, ``_util``, ``_sys`` and the
# path constants at import time, so those stay bound.
del _abc, _warnings, _Path, _preloaded
