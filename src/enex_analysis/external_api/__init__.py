"""External API loaders for enex_analysis_engine.

The loaders read their service keys from the caller: an explicit ``api_key``
argument or the ``KMA_API_KEY`` / ``NIER_API_KEY`` environment variables.
No key is shipped with the package.
"""

from __future__ import annotations

import os


class MissingApiKeyError(RuntimeError):
    """Raised when a loader needs a service key and none was supplied."""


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


__all__ = ["MissingApiKeyError", "resolve_api_key"]
