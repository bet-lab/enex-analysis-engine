"""Structure checks and pagination shared by the KMA and NIER loaders.

A decoded answer is only read through these helpers, so a body of the wrong
shape (JSON ``null``, an array, a string where an object belongs) or a total
count that is not a small whole number becomes a
:class:`~enex_analysis.external_api.ServiceResponseError` with a fixed message.
No text or number taken from the answer is put into the message, and every
error is raised outside any ``except`` block, so it has neither ``__cause__``
nor ``__context__``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, NamedTuple

from . import ServiceResponseError

# Largest total count accepted. A real answer for a few years of hourly or
# minute data is far below it; a larger number is treated as malformed.
MAX_TOTAL_COUNT = 10_000_000
_DIGITS = re.compile(r"[0-9]{1,8}")


def member(service: str, container: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Return ``container[key]`` when it is a JSON object, ``{}`` when the key is absent.

    Raises ``ServiceResponseError`` (fixed message) when the value is present
    but not an object, e.g. ``null``, an array or a string.
    """
    if key not in container:
        return {}
    value = container[key]
    if not isinstance(value, Mapping):
        raise ServiceResponseError(f"{service} response has an unexpected structure")
    return value


def envelope(service: str, payload: Any) -> Mapping[str, Any]:
    """Return the decoded body when it is a JSON object; otherwise raise ``ServiceResponseError``."""
    if not isinstance(payload, Mapping):
        raise ServiceResponseError(f"{service} response has an unexpected structure")
    return payload


def rows(service: str, value: Any) -> list[dict]:
    """Return the row objects of a page.

    An absent, ``null`` or empty-string value is an empty page; a single object
    is one row; a list must hold only objects. Anything else raises
    ``ServiceResponseError`` with a fixed message.
    """
    if value is None or value == "":
        return []
    if isinstance(value, Mapping):
        return [dict(value)]
    if isinstance(value, list) and all(isinstance(row, Mapping) for row in value):
        return [dict(row) for row in value]
    raise ServiceResponseError(f"{service} response has an unexpected structure")


def total_count(service: str, value: Any) -> int:
    """Return the announced total number of rows.

    Accepted: an integer (not a boolean) or a string of one to eight ASCII
    digits, between 0 and :data:`MAX_TOTAL_COUNT`. Anything else (absent,
    ``null``, negative, fractional, text, a container) raises
    ``ServiceResponseError`` with a fixed message that does not show the value.
    """
    number = -1
    if isinstance(value, int) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str) and _DIGITS.fullmatch(value):
        number = int(value)  # at most eight ASCII digits: cannot fail
    if not 0 <= number <= MAX_TOTAL_COUNT:
        raise ServiceResponseError(f"{service} response has no valid total count")
    return number


def page_number(service: str, value: Any) -> int | None:
    """Return the page number a page reports about itself, or ``None`` when it reports none.

    Absent (``None``) means "not reported". Otherwise the same forms as
    :func:`total_count` are accepted (an integer that is not a boolean, or one
    to eight ASCII digits), and the number must be at least 1; anything else
    raises ``ServiceResponseError`` with a fixed message that does not show
    the value.
    """
    if value is None:
        return None
    number = 0
    if isinstance(value, int) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str) and _DIGITS.fullmatch(value):
        number = int(value)
    if not 1 <= number <= MAX_TOTAL_COUNT:
        raise ServiceResponseError(f"{service} response has no valid page number")
    return number


class Page(NamedTuple):
    """One page as read from the service: its rows, announced total and self-reported page number."""

    items: list[dict]
    total: int
    number: int | None = None


class Collected(NamedTuple):
    """The rows :func:`collect_pages` received, and whether it stopped before the announced total was checked.

    ``stopped_early`` is ``True`` when paging ended at a page holding a
    repeated or unreadable measurement time: the rows are then not a complete
    answer, and a caller must never return or cache a frame built from them.
    """

    items: list[dict]
    stopped_early: bool = False


def collect_pages(
    service: str,
    fetch_page: Callable[[int], Page],
    instants: Callable[[list[dict]], Sequence[Hashable | None]] | None = None,
) -> Collected:
    """Request pages ``1, 2, ...`` until the announced total is reached, and return all rows.

    ``fetch_page(n)`` returns the rows of page ``n``, the total count that page
    announces and the page number it reports (``None`` when the answer has
    none). The total of the first page is the contract: a page with no rows
    before it is reached, or a final number of rows different from it (fewer
    or more), raises ``ServiceResponseError`` and no rows are returned, so a
    caller never caches a partial answer as a complete one. A first page that
    announces ``0`` and holds no rows returns ``Collected(items=[],
    stopped_early=False)``.

    Each page must also be the page asked for: a reported page number other
    than ``n`` raises ``ServiceResponseError`` before anything is returned,
    whatever the page holds (so the first page served again as page 2 but
    numbered 1 is this error). A page served again with a consistent number,
    or with none, repeats measurement times, and the frame builders refuse
    any answer in which a time occurs twice
    (:func:`~enex_analysis.external_api._quality.require_unique_times`).
    So that such a page does not keep the paging going up to a large
    announced total, ``instants(rows)`` gives each row of a page its
    measurement time as the frame builder reads it (any hashable value that
    is equal for equal instants, ``None`` for a row whose time cannot be
    read). At the first page holding a time already received, on an earlier
    page or earlier on the same page, or a time that cannot be read, no
    further page is requested and the rows so far are returned without the
    total check, with ``stopped_early=True`` (:class:`Collected`). The frame
    builder reads the same rows to the same instants, so it is certain to
    refuse that answer, naming the repeated time, or the unreadable or
    non-existent local time, with its 0-based row positions; the caller must
    therefore always pass the rows to it, and must refuse the answer itself
    if the builder unexpectedly accepts it. An unreadable time ends the paging because
    it cannot be compared: a page of such rows served again would otherwise
    keep the paging going up to the announced total.
    """
    collected: list[dict] = []
    announced: int | None = None
    received: set[Hashable] = set()
    page = 1
    while True:
        items, total, number = fetch_page(page)
        if announced is None:
            announced = total
        if number is not None and number != page:
            raise ServiceResponseError(
                f"{service} response page number does not match the page requested; nothing is returned or cached"
            )
        if not items:
            break
        collected.extend(items)
        if instants is not None:
            for instant in instants(items):
                if instant is None or instant in received:
                    # An unreadable or repeated time: the frame builder refuses the answer, so stop here.
                    return Collected(collected, stopped_early=True)
                received.add(instant)
        if len(collected) >= announced:
            break
        page += 1
    if len(collected) != announced:
        raise ServiceResponseError(
            f"{service} response is incomplete: the rows received do not match the total count the service "
            "announced; nothing is returned or cached"
        )
    return Collected(collected)


def refuse_if_stopped_early(collected: Collected, service: str) -> None:
    """Raise ``ServiceResponseError`` when paging stopped at a repeated or unreadable time.

    Called after the frame builder, which refuses such an answer with a
    message naming the rows; this is the second line, for a builder that
    accepted it anyway, so a frame built from a partial answer is never
    returned or cached.
    """
    if collected.stopped_early:
        raise ServiceResponseError(
            f"{service} paging stopped at a repeated or unreadable measurement time before the announced total "
            "was checked; the answer is incomplete, so nothing is returned or cached"
        )
