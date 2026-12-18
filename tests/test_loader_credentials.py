"""The weather and water loaders never carry a built-in credential."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from enex_analysis.external_api import kma_loader, nier_loader

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "enex_analysis"
# Long lowercase-hex words are the shape of the keys the old code embedded.
HEX_SECRET = re.compile(r"\b[0-9a-f]{40,}\b")


def _fail_http(*_args, **_kwargs):
    """Fail the test if a loader reaches the network layer."""
    raise AssertionError("HTTP layer must not be reached without a key")


@pytest.mark.parametrize(
    ("module", "getter", "variable"),
    [
        (kma_loader, "get_kma_api_key", "KMA_API_KEY"),
        (nier_loader, "get_nier_api_key", "NIER_API_KEY"),
    ],
)
def test_missing_key_raises_instead_of_returning_a_fallback(module, getter, variable, monkeypatch):
    """Without an argument or environment variable the getter raises and names the variable."""
    monkeypatch.delenv(variable, raising=False)
    with pytest.raises(RuntimeError, match=variable):
        getattr(module, getter)()


@pytest.mark.parametrize(
    ("module", "getter", "variable"),
    [
        (kma_loader, "get_kma_api_key", "KMA_API_KEY"),
        (nier_loader, "get_nier_api_key", "NIER_API_KEY"),
    ],
)
def test_key_comes_from_argument_first_then_environment(module, getter, variable, monkeypatch):
    """An explicit argument wins over the environment variable; blanks count as absent."""
    monkeypatch.setenv(variable, "env-value")
    assert getattr(module, getter)() == "env-value"
    assert getattr(module, getter)("arg-value") == "arg-value"
    monkeypatch.setenv(variable, "   ")
    with pytest.raises(RuntimeError, match=variable):
        getattr(module, getter)()


def test_kma_fetch_without_key_stops_before_any_request(monkeypatch, tmp_path):
    """A cache miss and no key raises before the HTTP layer is touched."""
    monkeypatch.delenv("KMA_API_KEY", raising=False)
    monkeypatch.setattr(kma_loader, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(kma_loader.requests, "get", _fail_http)
    with pytest.raises(RuntimeError, match="KMA_API_KEY"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-02")


def test_nier_fetch_without_key_stops_before_any_request(monkeypatch, tmp_path):
    """A cache miss and no key raises before the HTTP layer is touched."""
    monkeypatch.delenv("NIER_API_KEY", raising=False)
    monkeypatch.setattr(nier_loader, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(nier_loader.requests, "get", _fail_http)
    with pytest.raises(RuntimeError, match="NIER_API_KEY"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-02")


def test_source_tree_holds_no_long_hex_credential_literal():
    """No first-party source or doc file embeds a long hex token."""
    offenders = []
    for path in SRC_ROOT.rglob("*"):
        if "tmhp" in path.relative_to(SRC_ROOT).parts or path.suffix not in {".py", ".md", ".rst", ".toml"}:
            continue
        if HEX_SECRET.search(path.read_text(encoding="utf-8", errors="replace")):
            offenders.append(str(path.relative_to(SRC_ROOT)))
    assert offenders == []
