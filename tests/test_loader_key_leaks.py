"""A loader failure never exposes the service key: not in the exception, its chain, or urllib3 logs.

Both services take the key as a URL query parameter. Each case runs a real
``requests`` call against a local stub (``127.0.0.1``, port 0) or a closed port;
no external service is contacted. Keys are random per test and are never printed:
assertions report only whether a leak was found and where.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import socket
import threading
import traceback
import urllib.parse
import warnings
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from enex_analysis.external_api import (
    ServiceConnectionError,
    ServiceResponseError,
    kma_loader,
    nier_loader,
)
from enex_analysis.external_api import _http as http_mod

LOADERS = {
    "kma": (kma_loader, kma_loader.get_kma_weather_data),
    "nier": (nier_loader, nier_loader.get_nier_water_temp),
}


def make_key(shape: str) -> str:
    """Return a fresh random key: plain hex, hex with URL-reserved characters, or its percent-encoding."""
    core = secrets.token_hex(32)
    if shape == "hex":
        return core
    reserved = core[:32] + "+/=" + core[32:] + "=="
    return reserved if shape == "reserved" else urllib.parse.quote(reserved, safe="")


def _lower_percent(text: str) -> str:
    """Return ``text`` with every percent-escape in lowercase hex (``%2F`` -> ``%2f``)."""
    return re.sub(r"%[0-9A-F]{2}", lambda m: m.group(0).lower(), text)


ECHO_FORMS: dict[str, Callable[[str], str]] = {
    "raw": lambda k: k,
    "quote-safe-none": lambda k: urllib.parse.quote(k, safe=""),
    "quote-plus": urllib.parse.quote_plus,
    "quote-default": urllib.parse.quote,  # keeps "/"
    "lowercase-percent": lambda k: _lower_percent(urllib.parse.quote(k, safe="")),
    "double-encoded": lambda k: urllib.parse.quote(urllib.parse.quote(k, safe=""), safe=""),
    "double-quote-plus": lambda k: urllib.parse.quote_plus(urllib.parse.quote_plus(k)),
}


def leak_forms(key: str) -> set[str]:
    """Every spelling of ``key`` (and of its decoded form) that would count as a leak.

    Compared case-insensitively by :func:`leaks`, so upper- and lowercase
    percent-escapes are both found.
    """
    return {encode(value) for value in {key, urllib.parse.unquote(key)} for encode in ECHO_FORMS.values()}


def chain(exc: BaseException) -> list[BaseException]:
    """Return ``exc`` and every exception reachable through ``__cause__`` and ``__context__``."""
    seen: list[BaseException] = []
    stack: list[BaseException | None] = [exc]
    while stack:
        item = stack.pop()
        if item is None or any(item is s for s in seen):
            continue
        seen.append(item)
        stack += [item.__cause__, item.__context__]
    return seen


def leaks(
    key: str,
    exc: BaseException,
    records: list[logging.LogRecord],
    caught_warnings: list[warnings.WarningMessage] | None = None,
) -> list[str]:
    """Return the places (not the text) where any form of ``key`` occurs, ignoring case."""
    forms = {form.lower() for form in leak_forms(key)}
    places = {
        "str(exc)": str(exc),
        "repr(exc)": repr(exc),
        "vars(exc)": repr(vars(exc)),
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    }
    for depth, item in enumerate(chain(exc)):
        places[f"chain[{depth}] {type(item).__name__}"] = f"{item!s} {item!r} {item.args!r} {vars(item)!r}"
    for i, record in enumerate(records):
        places[f"log[{i}] {record.name}"] = f"{record.getMessage()} {record.msg!s} {record.args!r}"
    for i, warning in enumerate(caught_warnings or []):
        places[f"warning[{i}]"] = f"{warning.message!s} {warning.filename} {warning.line}"
    return [where for where, text in places.items() if any(form in text.lower() for form in forms)]


class _Stub(BaseHTTPRequestHandler):
    """Answers every GET according to ``server.mode``."""

    def log_message(self, *_args):
        """Keep the stub quiet (its log line would contain the request URL)."""

    def do_GET(self):  # noqa: N802  (http.server naming)
        """Serve an HTTP 500 or a service error that echoes the key.

        ``server.mode`` is ``"http500"``, ``"reflect"`` (the key in every form
        of ``ECHO_FORMS``) or ``"echo:<form>"`` (one form). ``server.code``,
        when set, replaces the result code ``30``; ``"echo-key"`` sends the
        key itself as the code.
        """
        if self.server.mode == "http500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"internal error for " + self.path.encode())
            return
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        sent = query.get("serviceKey", [""])[0]
        if self.server.mode.startswith("echo:"):
            echo = f"SERVICE_KEY_IS_NOT_REGISTERED_ERROR key={ECHO_FORMS[self.server.mode[5:]](sent)}"
        else:
            echo = "SERVICE_KEY_IS_NOT_REGISTERED_ERROR " + " ".join(f(sent) for f in ECHO_FORMS.values())
        code = getattr(self.server, "code", "30")
        if code == "echo-key":
            code = sent
        elif code == "echo-key-prefix":
            code = sent[:8]
        elif code == "echo-key-prefix-upper":
            code = sent[:8].upper()
        body = {
            "response": {"header": {"resultCode": code, "resultMsg": echo}},
            "getRealTimeWaterQualityList": {"header": {"code": code, "message": echo}},
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


@pytest.fixture
def stub_server() -> Iterator[ThreadingHTTPServer]:
    """A local HTTP stub on an ephemeral port, served from a background thread."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    server.mode = "reflect"  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def closed_port_url() -> str:
    """Return a URL on 127.0.0.1 whose port has nothing listening."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/endpoint"


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    """Keep requests from routing the loopback calls through a configured proxy."""
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


def run_case(case: str, loader: str, shape: str, stub_server, monkeypatch, tmp_path, caplog):
    """Call the loader against the given failure and return ``(key, exception, urllib3 records, warnings)``."""
    module, call = LOADERS[loader]
    key = make_key(shape)
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(module, "REQUEST_TIMEOUT_S", 10)
    if case == "refused":
        monkeypatch.setattr(module, "URL", closed_port_url())
    else:
        stub_server.mode = case
        monkeypatch.setattr(module, "URL", f"http://127.0.0.1:{stub_server.server_port}/endpoint")
    caplog.set_level(logging.DEBUG, logger="urllib3")
    with warnings.catch_warnings(record=True) as caught_warnings, pytest.raises(Exception) as caught:
        warnings.simplefilter("always")
        call("2024-01-01", "2024-01-01", api_key=key)
    records = [r for r in caplog.records if r.name.startswith("urllib3")]
    return key, caught.value, records, list(caught_warnings)


@pytest.mark.parametrize("shape", ["hex", "reserved", "percent-encoded"])
@pytest.mark.parametrize("loader", sorted(LOADERS))
@pytest.mark.parametrize("case", ["refused", "http500", "reflect"])
def test_no_form_of_the_key_escapes_a_failed_request(case, loader, shape, stub_server, monkeypatch, tmp_path, caplog):
    """Connection refused, HTTP 500 and a key-echoing service error: the key appears nowhere."""
    key, exc, records, caught_warnings = run_case(case, loader, shape, stub_server, monkeypatch, tmp_path, caplog)
    assert records, "urllib3 logged nothing, so the log check would be vacuous"
    assert leaks(key, exc, records, caught_warnings) == []


@pytest.mark.parametrize("form", sorted(ECHO_FORMS))
@pytest.mark.parametrize("loader", sorted(LOADERS))
def test_no_echoed_spelling_of_the_key_escapes(form, loader, stub_server, monkeypatch, tmp_path, caplog):
    """A service that echoes the key in any URL spelling leaks it nowhere (base64-like key with ``+/=``)."""
    key, exc, records, caught_warnings = run_case(
        f"echo:{form}", loader, "reserved", stub_server, monkeypatch, tmp_path, caplog
    )
    assert isinstance(exc, ServiceResponseError)
    assert records, "urllib3 logged nothing, so the log check would be vacuous"
    assert leaks(key, exc, records, caught_warnings) == []


@pytest.mark.parametrize("loader", sorted(LOADERS))
def test_transport_failure_is_a_safe_connection_error_without_a_chain(
    loader, stub_server, monkeypatch, tmp_path, caplog
):
    """A refused connection is reported by service and exception class only, with nothing chained."""
    _key, exc, _records, _warnings = run_case("refused", loader, "hex", stub_server, monkeypatch, tmp_path, caplog)
    assert isinstance(exc, ServiceConnectionError) and isinstance(exc, ConnectionError)
    assert exc.__cause__ is None and exc.__context__ is None
    assert str(exc) == f"{loader.upper()} request failed: ConnectionError"
    assert exc.status_code is None


@pytest.mark.parametrize("loader", sorted(LOADERS))
def test_http_error_reports_only_the_status(loader, stub_server, monkeypatch, tmp_path, caplog):
    """A non-200 answer names the service and the status code, nothing from the response."""
    _key, exc, _records, _warnings = run_case("http500", loader, "hex", stub_server, monkeypatch, tmp_path, caplog)
    assert isinstance(exc, ServiceConnectionError)
    assert exc.__cause__ is None and exc.__context__ is None
    assert str(exc) == f"{loader.upper()} request failed: HTTP 500"
    assert exc.status_code == 500


@pytest.mark.parametrize("loader", sorted(LOADERS))
def test_service_error_is_reported_by_a_fixed_message_for_its_code(loader, stub_server, monkeypatch, tmp_path, caplog):
    """No service text reaches the caller: the result code maps to a message written in this package."""
    _key, exc, _records, _warnings = run_case("reflect", loader, "reserved", stub_server, monkeypatch, tmp_path, caplog)
    assert isinstance(exc, ServiceResponseError) and isinstance(exc, ValueError)
    assert str(exc) == f"{loader.upper()} API error 30: service key is not registered"
    assert "SERVICE_KEY" not in str(exc)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("99", "API error 99: unknown error"),
        ("E_77", "API error E_77: unrecognised result code"),
        ("no such code!", "API error: unrecognised result code"),
        ("123456789", "API error: unrecognised result code"),
        (None, "API error: no result code"),
        ("echo-key", "API error: unrecognised result code"),
        ("echo-key-prefix", "API error: unrecognised result code"),
        ("echo-key-prefix-upper", "API error: unrecognised result code"),
    ],
)
@pytest.mark.parametrize("loader", sorted(LOADERS))
def test_unknown_result_codes_are_shown_only_when_short_and_plain(
    loader, code, expected, stub_server, monkeypatch, tmp_path, caplog
):
    """A code outside the table is shown only if it is a short token; the key, or any piece of it, never is."""
    stub_server.code = code
    key, exc, records, caught_warnings = run_case(
        "reflect", loader, "reserved", stub_server, monkeypatch, tmp_path, caplog
    )
    assert str(exc) == f"{loader.upper()} {expected}"
    assert leaks(key, exc, records, caught_warnings) == []


def test_log_filter_is_removed_after_the_request(stub_server, monkeypatch, tmp_path, caplog):
    """The redacting filter is attached only while a request runs."""
    run_case("http500", "kma", "hex", stub_server, monkeypatch, tmp_path, caplog)
    for name in ("urllib3", "urllib3.connectionpool", "urllib3.util.retry"):
        assert http_mod._FILTER not in logging.getLogger(name).filters


def test_overlapping_requests_mask_every_key(caplog):
    """Concurrent blocks with different keys share one filter that masks all of them."""
    keys = [secrets.token_hex(32) for _ in range(4)]
    logger = logging.getLogger("urllib3.connectionpool")
    caplog.set_level(logging.DEBUG, logger="urllib3")
    entered = threading.Barrier(len(keys))
    logged = threading.Barrier(len(keys))

    def worker(key: str) -> None:
        with http_mod.redacted_urllib3_logs([key]):
            entered.wait()
            logger.debug("GET /x?serviceKey=%s HTTP/1.1", key)
            logged.wait()

    threads = [threading.Thread(target=worker, args=(k,)) for k in keys]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    messages = [r.getMessage() for r in caplog.records if r.name == "urllib3.connectionpool"]
    assert len(messages) == len(keys)
    assert all(message == "GET /x?serviceKey=*** HTTP/1.1" for message in messages)
    assert http_mod._FILTER not in logger.filters


@pytest.mark.parametrize(
    "make_code",
    [
        lambda k: "X" + k,
        lambda k: k + "-",
        lambda k: "x" + k.upper(),
        lambda k: k,
        lambda k: k[:3],
    ],
    ids=["key-inside-code", "key-at-start", "key-other-case", "code-is-key", "code-is-key-piece"],
)
def test_short_key_is_never_shown_inside_or_as_a_piece_of_the_code(make_code):
    """No key length limit exists, so a short key may fit in a showable code; containment is checked both ways."""
    key = secrets.token_hex(3)  # 6 hex characters: a whole key fits in an 8-character code
    with pytest.raises(ServiceResponseError) as caught:
        http_mod.check_result_code("KMA", make_code(key), [key])
    assert key.lower() not in str(caught.value).lower()
    assert str(caught.value) == "KMA API error: unrecognised result code"


def test_request_still_running_stays_masked_after_another_one_finishes(caplog):
    """When one of two overlapping requests ends, the filter stays until the last one ends.

    The first block exits while the second is still open; the second then
    logs its key, which must be masked. The filter is removed only after the
    second block exits.
    """
    first_key, second_key = secrets.token_hex(32), secrets.token_hex(32)
    logger = logging.getLogger("urllib3.connectionpool")
    caplog.set_level(logging.DEBUG, logger="urllib3")
    both_open = threading.Barrier(2)
    first_done = threading.Event()

    def first() -> None:
        with http_mod.redacted_urllib3_logs([first_key]):
            both_open.wait()
        first_done.set()

    def second() -> None:
        with http_mod.redacted_urllib3_logs([second_key]):
            both_open.wait()
            first_done.wait(5)
            assert http_mod._FILTER in logger.filters, "filter removed while a request is still running"
            logger.debug("GET /x?serviceKey=%s HTTP/1.1", second_key)

    errors: list[BaseException] = []

    def run(target) -> None:
        try:
            target()
        except BaseException as exc:  # reported below without the key
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(f,)) for f in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [str(e) for e in errors] == []
    messages = [r.getMessage() for r in caplog.records if r.name == "urllib3.connectionpool"]
    assert len(messages) == 1
    assert second_key not in messages[0] and messages[0] == "GET /x?serviceKey=*** HTTP/1.1"
    assert http_mod._FILTER not in logger.filters


def test_redact_masks_raw_and_url_encoded_forms():
    """``redact`` replaces every spelling in ``ECHO_FORMS``, percent-escapes in either case."""
    key = secrets.token_hex(8) + "+/= " + secrets.token_hex(8)
    spellings = [encode(key) for encode in ECHO_FORMS.values()]
    spellings.append(urllib.parse.quote(key, safe="").lower())
    text = " | ".join(spellings)
    unmasked = [i for i, part in enumerate(http_mod.redact(text, [key]).split(" | ")) if part != "***"]
    assert unmasked == [], "spellings (by position) left unmasked"
