"""The API reference and the I/O guide name what the package actually provides.

The generated autosummary pages are committed (``autosummary_generate_overwrite
= False``), so they do not follow the code by themselves: a removed name stays
listed and a new public function is missing until the page is edited.
"""

from __future__ import annotations

import importlib
import inspect
import re
from pathlib import Path

import pytest

import enex_analysis

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "docs" / "source" / "api" / "generated"
IO_GUIDE = ROOT / "docs" / "source" / "guides" / "io-guide.md"

AUTOMODULE = re.compile(r"^\.\. automodule:: (\S+)$", re.MULTILINE)
ENTRY = re.compile(r"^ {6}(\w+)\s*$", re.MULTILINE)


def _page(name: str) -> tuple[str, list[str]]:
    text = (GENERATED / f"{name}.rst").read_text(encoding="utf-8-sig")
    match = AUTOMODULE.search(text)
    assert match, f"{name}.rst has no automodule directive"
    return match.group(1), ENTRY.findall(text)


PAGES = sorted(p.stem for p in GENERATED.glob("enex_analysis*.rst"))


@pytest.mark.parametrize("page", PAGES)
def test_every_listed_name_exists(page):
    """A page lists only names its module defines (a removed function is not left behind)."""
    module_name, names = _page(page)
    module = importlib.import_module(module_name)
    assert [n for n in names if not hasattr(module, n)] == []


DYNAMIC_CONTEXT_API = {
    # standalone tank step and its inputs and result (IO_DOCS: migrating from the earlier call forms)
    "solve_tank_step",
    "tank_mass_energy_residual",
    "TankStepInputs",
    "TankStepState",
    "TankProperties",
    "RefillPolicy",
    "MakeupPlan",
    "determine_tank_refill_flow",
    "update_refill_state",
    "check_makeup_against_bypass",
    "valve_hot_fraction",
    # thermostat helpers
    "determine_heat_source_on_off",
    "check_hp_schedule_active",
    # subsystem coupling contract and the shared engine
    "StepContext",
    "ControlState",
    "Subsystem",
    "SubsystemExergy",
    "StorageTankModel",
}


def test_the_dynamic_context_page_lists_the_documented_tank_api():
    """The page lists the standalone step solve, its inputs, the coupling contract and the engine; no more."""
    _, names = _page("enex_analysis.dynamic_context")
    assert set(names) == DYNAMIC_CONTEXT_API
    assert len(names) == len(set(names))


MODEL_MODULES = (
    "enex_analysis.electric_boiler",
    "enex_analysis.eb_stc_tank",
    "enex_analysis.eb_stc_preheat",
    "enex_analysis.eb_pv_ess",
    "enex_analysis.gas_boiler",
    "enex_analysis.gas_boiler_tank",
    "enex_analysis.solar_assisted_gas_boiler",
    "enex_analysis.tank_stratification_model",
    "enex_analysis.enex_engine",
    "enex_analysis.components.electric_heater",
    "enex_analysis.components.fan",
    "enex_analysis.components.pump",
)


def _section(text: str, title: str) -> str:
    start = text.index(f"\n## {title}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end > 0 else None]


def test_every_component_heading_in_the_io_guide_is_a_class():
    """Each model the I/O guide describes is a class of the package (no retired model keeps a section)."""
    classes = {
        name
        for module in MODEL_MODULES
        for name, obj in vars(importlib.import_module(module)).items()
        if inspect.isclass(obj)
    }
    section = _section(IO_GUIDE.read_text(encoding="utf-8"), "Component Models")
    # a model heading is a level-3 identifier, or a level-4 CamelCase one (not "Methods" or "Input Parameters")
    headings = re.findall(r"^### `?(\w+)`?$", section, re.M) + re.findall(
        r"^#### `?([A-Z]\w*[A-Z]\w*)`?$", section, re.M
    )
    assert headings, "the Component Models section has no model heading"
    assert [h for h in headings if h not in classes] == []


def test_storage_tank_models_have_no_system_update():
    """The guide describes the storage-tank models by ``analyze_steady``/``analyze_dynamic``, the methods they have."""
    from enex_analysis.electric_boiler import ElectricBoiler
    from enex_analysis.gas_boiler import GasBoiler
    from enex_analysis.gas_boiler_tank import GasBoilerTank

    for cls in (ElectricBoiler, GasBoiler, GasBoilerTank):
        assert not hasattr(cls, "system_update")
    section = _section(IO_GUIDE.read_text(encoding="utf-8"), "Component Models")
    for title in ("ElectricBoiler", "GasBoiler", "GasBoilerTank"):
        body = re.split(rf"\n#{{3,4}} {title}\n", section, maxsplit=1)[1]
        body = re.split(r"\n#{3,4} ", body, maxsplit=1)[0]
        assert "system_update" not in body, title
        assert "analyze_dynamic" in body, title


def test_the_stratified_tank_is_imported_from_its_module():
    """``StratifiedTankTDMA`` is not exported from the package root, and no document imports it from there."""
    assert not hasattr(enex_analysis, "StratifiedTankTDMA")
    docs = [ROOT / "README.md", ROOT / "IO_DOCS.md", ROOT / "EXAMPLES.md"]
    docs += sorted((ROOT / "docs" / "source").rglob("*.rst")) + sorted((ROOT / "docs" / "source").rglob("*.md"))
    docs += sorted((ROOT / "manuscripts").rglob("*.md"))
    wrong = [
        str(p.relative_to(ROOT)) for p in docs if "from enex_analysis import StratifiedTankTDMA" in p.read_text("utf-8")
    ]
    assert wrong == []


def test_the_io_guide_storage_tank_example_runs(capsys):
    """The guide's storage-tank example runs as written and returns one row per step."""
    from test_docs_examples import md_blocks, run_blocks

    blocks = [b for b in md_blocks(IO_GUIDE) if "analyze_dynamic(" in b]
    assert len(blocks) == 1, "the I/O guide should have one storage-tank example"
    namespace = run_blocks(blocks, "io-guide storage tank")
    capsys.readouterr()
    df = namespace["df"]
    assert len(df) == 6
    assert (df["dV_mix_w_out [m3/s]"] > 0).sum() == 3


def test_the_enex_functions_docstring_lists_what_the_module_provides():
    """Every function the module docstring lists is there; the tri-diagonal solvers live in ``enex_analysis.tdma``."""
    from enex_analysis import enex_functions, tdma

    listed_part = enex_functions.__doc__.split("The tri-diagonal solvers")[0]
    names = [n for n in re.findall(r"``(\w+)``", listed_part) if n not in {"enex_analysis", "tmhp"}]
    assert len(names) >= 20
    assert [n for n in names if not callable(getattr(enex_functions, n, None))] == []
    assert not hasattr(enex_functions, "TDMA")
    assert callable(tdma.TDMA) and callable(tdma.solve_tridiagonal_with_entry)
