"""Python examples in the user-facing docs run against the installed package."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "source"
RST_FILES = [
    DOCS / "getting-started" / "quickstart.rst",
    DOCS / "getting-started" / "configuration.rst",
    DOCS / "index.rst",
    DOCS / "guides" / "user-guide.rst",
]
README = ROOT / "README.md"
STALE_NAMES = ["enex_analysis_engine", "PV_to_Converter", "ElectricBoiler()"]

RST_BLOCK = re.compile(r"^\.\. code-block:: python\n\n((?:(?:   .*)?\n)+)", re.MULTILINE)
MD_BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)


def rst_blocks(path: Path) -> list[str]:
    """Return the Python code blocks of an rst file, dedented, in document order."""
    return [textwrap.dedent(m.group(1)) for m in RST_BLOCK.finditer(path.read_text(encoding="utf-8"))]


def md_blocks(path: Path) -> list[str]:
    """Return the fenced Python code blocks of a Markdown file in document order."""
    return [m.group(1) for m in MD_BLOCK.finditer(path.read_text(encoding="utf-8"))]


def run_blocks(blocks: list[str], label: str) -> dict:
    """Execute ``blocks`` in one shared namespace and return it.

    Each block is compiled with a file name that identifies it, so a failure
    points at the documentation example and not at this helper.
    """
    namespace: dict = {"__name__": "__docs_example__"}
    for index, block in enumerate(blocks, start=1):
        exec(compile(block, f"<{label} block {index}>", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("path", RST_FILES, ids=lambda p: p.name)
def test_every_python_block_in_the_rst_docs_runs(path, capsys):
    """Each documented snippet executes without error, blocks sharing one namespace per page."""
    blocks = rst_blocks(path)
    assert blocks, f"{path.name} has no Python block to check"
    run_blocks(blocks, path.name)
    capsys.readouterr()


def test_quickstart_blocks_produce_the_documented_results(capsys):
    """The Quick Start numbers are the ones the text claims."""
    namespace = run_blocks(rst_blocks(DOCS / "getting-started" / "quickstart.rst"), "quickstart")
    capsys.readouterr()
    assert namespace["snapshot"]["E_heater [W]"] == 6000.0
    df = namespace["df"]
    assert len(df) == 120
    assert {"T_tank_w [°C]", "E_heater [W]", "X_serv_net [W]", "E_tot [W]"} <= set(df.columns)
    assert namespace["electricity_kWh"] > 0.0
    assert 0.0 < namespace["eff"].X_eff_sys <= 1.0


def test_user_guide_blocks_produce_the_documented_results(capsys):
    """The user guide's snapshot, unit conversion and component defaults match its prose."""
    namespace = run_blocks(rst_blocks(DOCS / "guides" / "user-guide.rst"), "user-guide")
    capsys.readouterr()
    assert namespace["snapshot"]["E_heater [W]"] == 6000.0
    assert namespace["tap_flow_m3_per_s"] == pytest.approx(1.0e-4)
    assert namespace["T_K"] == pytest.approx(298.15)
    assert namespace["pv"].eta_ctrl == 0.95
    assert namespace["ess"].eta_ess_chg == namespace["ess"].eta_ess_dis == 0.90


def test_readme_python_blocks_run(capsys):
    """The README's Python examples execute too."""
    blocks = md_blocks(README)
    assert blocks, "README has no Python block to check"
    run_blocks(blocks, "README")
    capsys.readouterr()


@pytest.mark.parametrize("path", [*RST_FILES, README], ids=lambda p: p.name)
def test_docs_do_not_mention_names_that_do_not_exist(path):
    """Imports and classes from the retired interface stay out of the docs."""
    text = path.read_text(encoding="utf-8")
    found = [name for name in STALE_NAMES if name in text and not _is_negated(text, name)]
    assert found == []


def _is_negated(text: str, name: str) -> bool:
    """Return True when every mention of ``name`` is inside a sentence saying it does not apply.

    The README states that the older zero-argument ``ElectricBoiler()`` example
    does not describe the class; that sentence is not a stale example.
    """
    lines = [line for line in text.splitlines() if name in line]
    return all("older" in line or "does not describe" in line for line in lines)


IO_GUIDE = DOCS / "guides" / "io-guide.md"
IMPORT_LINE = re.compile(r"^(?:from enex_analysis\S* import .+|import enex_analysis\S*)$", re.MULTILINE)


def test_io_guide_imports_resolve():
    """Every ``enex_analysis`` import written in the I/O guide's Python blocks names something that exists.

    Before, the guide imported ``C2K``, ``K2C`` and ``print_balance`` from the
    package root, which raises ``ImportError``.
    """
    lines = [line for block in md_blocks(IO_GUIDE) for line in IMPORT_LINE.findall(block)]
    assert lines, "the I/O guide has no enex_analysis import to check"
    failures = []
    for line in lines:
        try:
            exec(compile(line, "<io-guide import>", "exec"), {})  # noqa: S102
        except ImportError as exc:
            failures.append(f"{line}: {exc}")
    assert failures == []


def test_io_guide_print_balance_example_runs(capsys):
    """The I/O guide's "Printing Balances" block runs as written, after its import, and prints both balances.

    Before, it called ``print_balance(boiler.exergy_balance)`` on the README's
    ``ElectricBoiler``, which has no balance attributes (``AttributeError``).
    """
    blocks = [block for block in md_blocks(IO_GUIDE) if "print_balance(" in block and "import print_balance" in block]
    assert len(blocks) == 1, "the I/O guide should have one print_balance example"
    run_blocks(blocks, "io-guide print_balance")
    printed = capsys.readouterr().out
    assert "EXERGY BALANCE" in printed and "ENTROPY BALANCE" in printed
