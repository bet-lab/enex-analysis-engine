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
* :func:`redact` masks the key in text a service sends back.

What is *not* covered: ``http.client.HTTPConnection.debuglevel > 0`` makes the
standard library print the raw request line to stdout, outside logging.
"""

from __future__ import annotations

import logging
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


def secret_forms(secret: str) -> set[str]:
    """Return the spellings of ``secret`` that can appear in a URL or a message.

    The raw text, its percent-encoding with no safe characters
    (``urllib.parse.quote(secret, safe="")``), and its form encoding
    (``quote_plus``). Empty strings are dropped. Pure function.
    """
    forms = {secret, urllib.parse.quote(secret, safe=""), urllib.parse.quote_plus(secret)}
    return {form for form in forms if form}


def redact(text: str, secrets: Iterable[str]) -> str:
    """Return ``text`` with every form (see :func:`secret_forms`) of each secret replaced by ``***``.

    Longer forms are replaced first so a form that contains another is masked
    whole. Pure function.
    """
    forms = sorted({form for secret in secrets for form in secret_forms(secret)}, key=len, reverse=True)
    for form in forms:
        text = text.replace(form, MASK)
    return text


class _RedactingFilter(logging.Filter):
    """Mask the active secrets in every record of the logger it is attached to.

    The formatted message (``record.getMessage()``) is masked and stored in
    ``record.msg`` with ``record.args`` cleared, so a handler that formats the
    record later cannot re-insert an argument that held the key.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite ``record`` with the active secrets masked; never drop it."""
        forms = _ACTIVE_FORMS
        if forms:
            try:
                message = record.getMessage()
            except Exception:  # a malformed record: keep only the template, never the arguments
                message = str(record.msg)
            for form in forms:
                message = message.replace(form, MASK)
            record.msg = message
            record.args = ()
        return True


_LOCK = threading.Lock()
_ACTIVE: Counter[str] = Counter()
_ACTIVE_FORMS: tuple[str, ...] = ()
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
    global _ACTIVE_FORMS
    forms = [form for secret in secrets for form in secret_forms(secret)]
    with _LOCK:
        if not _ATTACHED:
            for target in _urllib3_loggers():
                target.addFilter(_FILTER)
                _ATTACHED.append(target)
        _ACTIVE.update(forms)
        _ACTIVE_FORMS = tuple(sorted(_ACTIVE, key=len, reverse=True))
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE.subtract(forms)
            for form in [f for f, n in _ACTIVE.items() if n <= 0]:
                del _ACTIVE[form]
            _ACTIVE_FORMS = tuple(sorted(_ACTIVE, key=len, reverse=True))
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
