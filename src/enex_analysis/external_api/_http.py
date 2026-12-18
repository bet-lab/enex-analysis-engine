"""Key-safe HTTP access for the external-data loaders.

The KMA and NIER services require the service key as a URL query parameter, so
the request URL is a secret. This module keeps it out of everything a caller
might print or log:

* transport failures and non-200 answers become
  :class:`~enex_analysis.external_api.ServiceConnectionError`, raised outside the
  ``except`` block so neither ``__cause__`` nor ``__context__`` refers to the
  ``requests`` exception that holds the URL;
* while a request runs, records of the ``urllib3`` loggers (which log the
  request line and retry history at DEBUG) are rewritten with the key masked;
* a service error is reported by :func:`check_result_code` with a message
  written in this package for its result code: no text a service sends back
  is ever put into an exception, warning or log;
* :func:`redact` masks the key, in every URL spelling, in text that may hold a
  URL (defence in depth; the loaders do not rely on it for service text).

What is *not* covered: ``http.client.HTTPConnection.debuglevel > 0`` makes the
standard library print the raw request line to stdout, outside logging.
"""

from __future__ import annotations

import logging
import re
import threading
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import requests

from . import ServiceConnectionError, ServiceResponseError

MASK = "***"
# Loggers of urllib3 that write a request URL (request line, redirects, retry
# history). Children of "urllib3" that exist when a request starts are added too.
_URLLIB3_LOGGERS = (
    "urllib3",
    "urllib3.connectionpool",
    "urllib3.poolmanager",
    "urllib3.util.retry",
    "urllib3.connection",
    "urllib3.response",
)


def _encodings(text: str) -> set[str]:
    """Return the URL encodings of ``text``: ``quote`` with no safe character, default ``quote`` and ``quote_plus``."""
    return {urllib.parse.quote(text, safe=""), urllib.parse.quote(text), urllib.parse.quote_plus(text)}


def secret_forms(secret: str) -> set[str]:
    """Return the spellings of ``secret`` that can appear in a URL or a message.

    The raw text; its percent-encoding with no safe character
    (``urllib.parse.quote(secret, safe="")``), with the default safe ``/``
    (``quote(secret)``) and in form encoding (``quote_plus``); and each of those
    encoded once more (double encoding). Percent-escapes are matched without
    regard to case by :func:`redact`, so ``%2F`` and ``%2f`` are one form.
    Empty strings are dropped. Pure function.
    """
    once = _encodings(secret)
    forms = {secret} | once | {twice for form in once for twice in _encodings(form)}
    return {form for form in forms if form}


def _pattern(forms: Iterable[str]) -> re.Pattern[str] | None:
    """Return one case-insensitive pattern matching any of ``forms``, longest first, or ``None`` if empty."""
    ordered = sorted(set(forms), key=len, reverse=True)
    if not ordered:
        return None
    return re.compile("|".join(re.escape(form) for form in ordered), re.IGNORECASE)


def redact(text: str, secrets: Iterable[str]) -> str:
    """Return ``text`` with every form (see :func:`secret_forms`) of each secret replaced by ``***``.

    Matching ignores case, so lower- and uppercase percent-escapes are both
    masked; longer forms win, so a form that contains another is masked whole.
    Pure function.
    """
    pattern = _pattern(form for secret in secrets for form in secret_forms(secret))
    return text if pattern is None else pattern.sub(MASK, text)


# Result codes of the data.go.kr OpenAPI gateway, which serves both the KMA and
# the NIER service. A service error is reported with these texts only.
RESULT_CODES = {
    "01": "application error",
    "02": "database error",
    "03": "no data",
    "04": "HTTP error",
    "05": "service timed out",
    "10": "invalid request parameter",
    "11": "missing mandatory request parameter",
    "12": "no such OpenAPI service, or it was withdrawn",
    "20": "service access denied",
    "21": "service key temporarily disabled",
    "22": "request limit exceeded",
    "30": "service key is not registered",
    "31": "service key has expired",
    "32": "unregistered IP address",
    "33": "unsigned call",
    "99": "unknown error",
}
OK_CODE = "00"
_SHOWABLE_CODE = re.compile(r"[0-9A-Za-z_-]{1,8}")


def check_result_code(service: str, code: Any, secrets: Iterable[str]) -> None:
    """Return if ``code`` is the success code ``"00"``; otherwise raise ``ServiceResponseError``.

    The message is ``"<service> API error <code>: <text>"`` with ``text`` taken
    from :data:`RESULT_CODES`, never from the response. A code outside the table
    is shown (as ``unrecognised result code``) only when it is a short plain
    token (``[0-9A-Za-z_-]{1,8}``) that, ignoring case, neither is a substring
    of any form of the secrets nor contains one (so neither a piece of a key
    nor a whole short key is ever shown); otherwise only the fact that it was unrecognised is reported. A
    missing code is ``no result code``.

    Raises
    ------
    ServiceResponseError
        For every code but ``"00"``. Raised with no chained exception.
    """
    if code == OK_CODE:
        return
    if code is None:
        raise ServiceResponseError(f"{service} API error: no result code")
    text = str(code) if isinstance(code, (str, int)) and not isinstance(code, bool) else ""
    if text in RESULT_CODES:
        raise ServiceResponseError(f"{service} API error {text}: {RESULT_CODES[text]}")
    # A code could be a piece of the key echoed back, or (keys have no minimum
    # length) hold a whole short key: show it only if, ignoring case, it is
    # contained in no spelling of any secret and contains none.
    lowered = text.lower()
    forms = [form.lower() for secret in secrets for form in secret_forms(secret)]
    overlaps = any(lowered in form or form in lowered for form in forms)
    if _SHOWABLE_CODE.fullmatch(text) and not overlaps:
        raise ServiceResponseError(f"{service} API error {text}: unrecognised result code")
    raise ServiceResponseError(f"{service} API error: unrecognised result code")


class _RedactingFilter(logging.Filter):
    """Mask the active secrets in every record of the logger it is attached to.

    The formatted message (``record.getMessage()``) is masked and stored in
    ``record.msg`` with ``record.args`` cleared, so a handler that formats the
    record later cannot re-insert an argument that held the key.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite ``record`` with the active secrets masked; never drop it."""
        pattern = _ACTIVE_PATTERN
        if pattern is not None:
            try:
                message = record.getMessage()
            except Exception:  # a malformed record: keep only the template, never the arguments
                message = str(record.msg)
            record.msg = pattern.sub(MASK, message)
            record.args = ()
        return True


_LOCK = threading.Lock()
_ACTIVE: Counter[str] = Counter()
_ACTIVE_PATTERN: re.Pattern[str] | None = None
_FILTER = _RedactingFilter()
_ATTACHED: list[logging.Logger] = []


def _urllib3_loggers() -> list[logging.Logger]:
    """Return the urllib3 loggers to guard: the known ones plus any existing child."""
    names = set(_URLLIB3_LOGGERS)
    names.update(
        name
        for name, obj in list(logging.root.manager.loggerDict.items())
        if isinstance(obj, logging.Logger) and name.startswith("urllib3.")
    )
    return [logging.getLogger(name) for name in sorted(names)]


@contextmanager
def redacted_urllib3_logs(secrets: Iterable[str]) -> Iterator[None]:
    """Mask ``secrets`` in urllib3 log records for the duration of the block.

    Safe for concurrent use: overlapping blocks (other threads, other keys)
    share one filter that masks every secret of every open block; the filter is
    attached on the first entry and removed in ``finally`` when the last block
    exits.
    """
    global _ACTIVE_PATTERN
    forms = [form for secret in secrets for form in secret_forms(secret)]
    with _LOCK:
        if not _ATTACHED:
            for target in _urllib3_loggers():
                target.addFilter(_FILTER)
                _ATTACHED.append(target)
        _ACTIVE.update(forms)
        _ACTIVE_PATTERN = _pattern(_ACTIVE)
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE.subtract(forms)
            for form in [f for f, n in _ACTIVE.items() if n <= 0]:
                del _ACTIVE[form]
            _ACTIVE_PATTERN = _pattern(_ACTIVE)
            if not _ACTIVE:
                for target in _ATTACHED:
                    target.removeFilter(_FILTER)
                _ATTACHED.clear()


def fetch_json(service: str, url: str, params: dict[str, Any], secrets: Iterable[str], timeout: float) -> Any:
    """GET ``url`` with ``params`` and return the decoded JSON body.

    Parameters
    ----------
    service:
        Service name used in error messages.
    url, params, timeout:
        Passed to ``requests.get``.
    secrets:
        Key values that appear in ``params``; masked in urllib3 logs during the
        request.

    Raises
    ------
    ServiceConnectionError
        On any failure of ``requests.get`` (message: service and exception class
        name) or a status other than 200 (message: service and status). Raised
        with no chained exception.
    ServiceResponseError
        If the body is not JSON. Raised with no chained exception.

    Effects
    -------
    One HTTP request; temporarily attaches a filter to the urllib3 loggers.
    """
    secrets = list(secrets)
    transport_failure: str | None = None
    response = None
    with redacted_urllib3_logs(secrets):
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except Exception as exc:  # every transport exception may carry the URL; keep only its class name
            transport_failure = type(exc).__name__
    # Raised here, after the handler has finished, so the new exception has no
    # __context__ pointing at the exception that holds the URL.
    if transport_failure is not None or response is None:
        raise ServiceConnectionError(service, reason=transport_failure)
    if response.status_code != 200:
        raise ServiceConnectionError(service, status_code=int(response.status_code))
    undecodable = False
    try:
        payload = response.json()
    except ValueError:
        undecodable = True
    if undecodable:
        raise ServiceResponseError(f"{service} response could not be decoded as JSON")
    return payload
