"""External API loaders for enex_analysis_engine.

The loaders read their service keys from the caller: an explicit ``api_key``
argument or the ``KMA_API_KEY`` / ``NIER_API_KEY`` environment variables.
No key is shipped with the package.

Both services take the key as a URL query parameter (``serviceKey``), so the
request URL contains it. The loaders therefore never let a URL or a raw
transport exception escape: failures are raised as the exceptions below, whose
messages and exception chains contain only the service name, an exception class
name, an HTTP status or a service result code with a message written in this
package. Text returned by a service is never shown.
"""

from __future__ import annotations

import os


class ExternalApiError(Exception):
    """Base class of the errors raised by the external-data loaders.

    No message of this hierarchy contains a service key.
    """


class MissingApiKeyError(ExternalApiError, RuntimeError):
    """Raised when a loader needs a service key and none was supplied."""


class ServiceConnectionError(ExternalApiError, ConnectionError):
    """A request to an external service failed in transport or with a non-200 HTTP status.

    Raised with no ``__cause__`` or ``__context__``, because the underlying
    ``requests`` exception carries the request URL, which contains the key.

    Attributes
    ----------
    service:
        Service name, e.g. ``"KMA"``.
    reason:
        Class name of the transport exception (e.g. ``"ConnectionError"``), or
        ``None`` for an HTTP status failure.
    status_code:
        HTTP status of the answer, or ``None`` for a transport failure.
    """

    def __init__(self, service: str, reason: str | None = None, status_code: int | None = None):
        what = f"HTTP {status_code}" if status_code is not None else (reason or "unknown error")
        super().__init__(f"{service} request failed: {what}")
        self.service = service
        self.reason = reason
        self.status_code = status_code


class ServiceResponseError(ExternalApiError, ValueError):
    """An external service answered, but with an error code or an unreadable body.

    The message names the service and, for an error code, the code and a fixed
    description of it; no text taken from the answer is included.
    """


def resolve_api_key(explicit: str | None, env_var: str, service: str) -> str:
    """Return the service key from the argument or the environment.

    Parameters
    ----------
    explicit:
        Key passed by the caller. Used first when it is not blank.
    env_var:
        Name of the environment variable consulted when ``explicit`` is
        ``None`` or blank.
    service:
        Human-readable service name used only in the error message.

    Returns
    -------
    str
        The non-blank key, stripped of surrounding whitespace.

    Raises
    ------
    MissingApiKeyError
        If neither source supplies a non-blank key. The message names the
        variable to set and never contains a key value.

    Notes
    -----
    Reads ``os.environ``; has no other side effect and performs no network
    access.
    """
    for candidate in (explicit, os.environ.get(env_var)):
        if candidate is not None and candidate.strip():
            return candidate.strip()
    raise MissingApiKeyError(
        f"No {service} API key available: set the {env_var} environment variable or pass api_key=... explicitly."
    )


__all__ = [
    "ExternalApiError",
    "MissingApiKeyError",
    "ServiceConnectionError",
    "ServiceResponseError",
    "resolve_api_key",
]
