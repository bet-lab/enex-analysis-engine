"""Every public class constructor of the package has type hints that resolve at runtime.

``typing.get_type_hints`` evaluates the annotations in the defining module's
namespace, so a name imported only for type checking (``if TYPE_CHECKING:``)
raises ``NameError`` there.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import typing

import pytest

import enex_analysis
from enex_analysis.solar_site import Site


def public_classes() -> dict[str, type]:
    """``{module.Class: class}`` for each public class with its own constructor in the package's public modules."""
    found: dict[str, type] = {}
    for info in pkgutil.iter_modules(enex_analysis.__path__):
        if info.name.startswith("_") or info.name == "tmhp":
            continue
        module = importlib.import_module(f"enex_analysis.{info.name}")
        for name, obj in vars(module).items():
            own = inspect.isclass(obj) and obj.__module__ == module.__name__ and "__init__" in vars(obj)
            if own and not name.startswith("_"):
                found[f"{info.name}.{name}"] = obj
    return found


CLASSES = public_classes()

SOLAR_MODELS = [
    "electric_boiler.ElectricBoiler",
    "gas_boiler_tank.GasBoilerTank",
    "solar_assisted_gas_boiler.SolarAssistedGasBoiler",
    "eb_stc_tank.EB_STC_tank",
    "eb_stc_preheat.EB_STC_preheat",
    "eb_pv_ess.EB_PV_ESS",
]


@pytest.mark.parametrize("name", sorted(CLASSES))
def test_constructor_type_hints_resolve(name):
    typing.get_type_hints(CLASSES[name].__init__)


@pytest.mark.parametrize("name", SOLAR_MODELS)
def test_the_site_parameter_resolves_to_the_site_class(name):
    """The models that place the sun take ``site: Site | None``; the hint names the class itself."""
    assert name in CLASSES
    assert typing.get_type_hints(CLASSES[name].__init__)["site"] == Site | None
