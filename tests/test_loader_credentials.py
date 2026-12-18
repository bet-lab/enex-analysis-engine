"""The weather and water loaders never carry a built-in credential."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

from enex_analysis.external_api import kma_loader, nier_loader

ROOT = Path(__file__).resolve().parents[1]
SUBMODULE = "src/enex_analysis/tmhp"
# SHA-256 of the service key that the KMA and NIER loaders embedded (one value,
# shared by both, introduced in 2f6e5b3 and removed in 095f0db). Only the hash is
# stored; the tests never print a matching token.
REMOVED_KEY_SHA256 = frozenset({"1c9f3007b8af295e577702d91c1a3eec7b055a5eba9d44676ddaede5f5ab1c25"})
# Tokens of 40+ characters: plain alphanumeric runs, and runs that may include
# the base64 / URL-encoding characters a data.go.kr key can carry.
TOKENS = (re.compile(r"[0-9A-Za-z]{40,}"), re.compile(r"[0-9A-Za-z+/=%_-]{40,}"))
KEY_ASSIGNMENT = re.compile(r"""(?i)(?:api_?key|service_?key|auth_?key)\s*=\s*["'][^"'\s]{20,}["']""")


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


def tracked_text_files() -> list[Path]:
    """Return every git-tracked text file outside the TMHP submodule: docs, tests, ``uv.lock`` and notebooks included."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout.decode(
        "utf-8", errors="replace"
    )
    files = []
    for name in filter(None, listed.split("\0")):
        if name == SUBMODULE or name.startswith(SUBMODULE + "/"):
            continue
        path = ROOT / name
        if not path.is_file():
            continue
        if b"\0" in path.read_bytes()[:8192]:
            continue  # binary
        files.append(path)
    return files


def test_tracked_files_scan_covers_docs_tests_and_the_lock_file():
    """The scan reaches beyond the package: documentation, tests and the lock file are read (notebooks too, when tracked)."""
    names = {p.relative_to(ROOT).as_posix() for p in tracked_text_files()}
    assert "uv.lock" in names
    assert "tests/test_loader_credentials.py" in names
    assert any(n.startswith("docs/") for n in names)
    assert not any(n.startswith(SUBMODULE + "/") for n in names)


def test_no_tracked_file_contains_the_removed_service_key():
    """No token of 40+ characters in any tracked text file hashes to the removed key."""
    offenders = set()
    for path in tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in TOKENS:
            for match in pattern.finditer(text):
                if hashlib.sha256(match.group().encode()).hexdigest() in REMOVED_KEY_SHA256:
                    offenders.add(path.relative_to(ROOT).as_posix())
    assert sorted(offenders) == []


def test_no_tracked_file_assigns_a_key_literal():
    """No tracked text file assigns a long literal to an ``api_key``/``service_key``/``auth_key`` name."""
    offenders = []
    for path in tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        offenders += [
            f"{path.relative_to(ROOT).as_posix()}:{text.count(chr(10), 0, m.start()) + 1}"
            for m in KEY_ASSIGNMENT.finditer(text)
        ]
    assert offenders == []


def test_key_hash_check_detects_the_token_shape():
    """Self-check of the detector on a random key: the hash comparison finds it in URL and quoted form."""
    import secrets

    key = secrets.token_hex(32)
    digest = hashlib.sha256(key.encode()).hexdigest()
    for text in (f'return "{key}"', f"https://x/?serviceKey={key}&pageNo=1", f"key:{key}\n"):
        hashes = {hashlib.sha256(m.group().encode()).hexdigest() for p in TOKENS for m in p.finditer(text)}
        assert digest in hashes
    assert KEY_ASSIGNMENT.search(f'api_key = "{key}"')
