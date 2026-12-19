Configuration
=============

This page explains how the models and the optional data services are configured.

Model Parameters
----------------

Models are configured through explicit constructor arguments, not by setting
attributes after construction. For the electric boiler the arguments are
documented in :doc:`quickstart`; the ambient (dead-state) temperature is passed
per call as ``T0`` in °C:

.. code-block:: python

   from enex_analysis.electric_boiler import ElectricBoiler

   boiler = ElectricBoiler(
       heater_capacity=3000.0,
       V_tank_full=0.15,
       T_sup_w_C=10.0,
       T_tank_w_lower_bound_C=45.0,
       T_tank_w_upper_bound_C=55.0,
       T_tank_w_in_C=10.0,
       T_mix_w_out_C=40.0,
       dV_mix_w_out_max=5.0e-5,
       UA_tank=1.5,                      # tank loss coefficient [W/K]
       prevent_simultaneous_flow=False,
   )
   cold_day = boiler.analyze_steady(T_tank_w=50.0, T0=-5.0, Q_heat_target=1.0)
   mild_day = boiler.analyze_steady(T_tank_w=50.0, T0=15.0, Q_heat_target=1.0)

.. note::
   The reference temperature should represent the ambient conditions. Typical
   values are 0 °C, 10 °C or 25 °C. Use the same ``T0`` for every model you
   compare.

Physical Constants
------------------

Water properties and unit conversions come from the embedded TMHP package:

.. code-block:: python

   from enex_analysis.tmhp.calc_util import L2m3
   from enex_analysis.tmhp.constants import c_w, rho_w

   print(rho_w, c_w)                 # 1000 kg/m³, 4186 J/(kg·K)
   six_litres_per_minute = 6.0 * L2m3 / 60.0   # [m³/s]

The constants are module values; changing them affects every model that
imports them.

External Data Services
----------------------

Weather and water-temperature loaders (``enex_analysis.external_api``) and the
HTTP service (``enex_analysis.api``) read their configuration from the
environment. No credentials or data paths are built into the package.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Meaning
   * - ``KMA_API_KEY``
     - Service key for the KMA ASOS hourly loader. Alternatively pass ``api_key=``.
   * - ``NIER_API_KEY``
     - Service key for the NIER water-temperature loader. Alternatively pass ``api_key=``.
   * - ``ENEX_DATA_DIR``
     - Directory with the one-day DHW and outdoor-temperature profile files used by the
       ``Mild``, ``Summer`` and ``Winter`` API profiles, each as plain ``.csv`` or the same name
       plus ``.gz``, ``.bz2``, ``.xz`` or ``.zip`` (exactly one form per file).
   * - ``ENEX_ANNUAL_DATA_PATH``
     - Annual result table served by the ``/annual-data`` and ``/cycle-diagram`` routes. It must
       have a finite, strictly increasing ``time_h`` [h] column and a finite ``E_tot [W]`` column.

Keep the values in a local ``.env`` file at the repository root. The file is
git-ignored; ``.env.example`` lists the variables. The package does not read
``.env`` by itself, so load it when you run a script or notebook:

.. code-block:: bash

   cp .env.example .env          # then fill in the values
   git check-ignore -v .env      # confirms .env will not be committed
   uv run --env-file .env python my_script.py
   uv run --env-file .env jupyter lab

Do not pass a key literal as ``api_key=`` in code or notebooks that are
committed.

A call answered from the cache needs no key and sends no request; a key is
needed only on a cache miss. A missing key then raises ``MissingApiKeyError``
before any request is sent. Both
services take the key in the request URL, so a failed request is reported as
``ServiceConnectionError`` (transport failure or non-200 status; a
``ConnectionError``) or ``ServiceResponseError`` (a ``ValueError``: a service
error code, an unreadable body, a body that is not the expected JSON object, a
``totalCount`` that is not a whole number from 0 to 10,000,000 (``true`` and
``false`` are not counts), a partial answer whose rows do not add up to the
``totalCount`` of the first page, or a page that reports a ``pageNo`` other
than the page requested; such an answer is never returned or cached). Their
messages name only the
service, the exception class, the HTTP status, or the service's result code
with a fixed description written in this package (for example ``KMA API error 30: service
key is not registered``); text the service sends back is never shown, and no
exception is chained. While a request runs, ``urllib3`` log records are
rewritten with the key, in every URL spelling, masked as ``***``. Setting
``http.client.HTTPConnection.debuglevel`` above 0 prints the raw request line,
key included, to standard output; this cannot be masked, so do not enable it
with a real key.

The API
answers a missing data file with an explicit HTTP error (503 not configured,
404 file not found, 422 a file that cannot be opened or unusable content such
as an empty, malformed or ambiguous CSV (a record with more or fewer fields
than the header, empty trailing fields included, or a repeated column name),
an unsupported compression (tar, zstd, an encrypted zip member or a zip
method other than stored, deflate, bzip2 or lzma), a C0 control character other
than tab, CR and LF, a missing required column (a weather profile needs columns
named exactly ``지점`` and ``기온(°C)``, and a day of rows of station 108),
a profile present in more than one compressed form, or a
non-numeric, boolean or non-finite value) instead of simulating with
placeholder weather. Error messages name only the file's base name, never its
directory. The file formats are listed in the
:doc:`I/O guide <../guides/io-guide>`.

Loader output keeps missing readings visible: values the service did not
report, and values that are not finite numbers (``inf``, text, and the
booleans ``true``/``false``), are NaN and flagged in ``*_missing`` columns, and
only short interior gaps (``max_gap_hours``, default 3 h) are interpolated and
flagged ``*_filled``; a gap whose two bracketing observations are exactly
``max_gap_hours`` apart is bridged, whatever rows come before it. No returned
or cached value is ``inf``: a filled value lies between its two finite
observations (the midpoint of -1e308 and 1e308 is 0), and a finite reading
whose converted value is not finite (a KMA irradiance above about 6.5e305
MJ/m², whose W/m² value exceeds the float range) is missing, not ``inf``.

A measurement time must be a full date and clock time: ``YYYY-MM-DD HH:MM``
with optional seconds and fraction (``2024-01-01 13:00``,
``2024-01-01T13:00:00.5``), the date also as ``YYYY/MM/DD`` or ``YYYYMMDD``,
and an optional ``Z`` or ``±HH:MM`` offset (times with one are converted to
Asia/Seoul, times without one are Asia/Seoul wall-clock times; a column may not
mix the two). Each row is parsed on its own, so rows may differ in fraction and
offset spelling. Fields are matched by exact name. NIER times come from
exactly one of these schemes, and an answer must use exactly one: ``msrDate``
plus an hour in ``msrTime``, ``MSR_DATE`` plus ``MSR_TIME``, ``msrDate`` alone
or ``MSR_DATE`` alone holding a full date and time, or ``msr_dt`` as exactly
twelve digits ``YYYYMMDDHHMM``. An answer with none of them, or with the fields
of two (``msrDate`` and ``msr_dt``), raises ``ValueError`` naming the time
fields found; no other field (``updateTime``, any name that merely contains
"date" or "time") is read as the measurement time. The NIER water temperature
is ``M38``, ``m38`` or ``ITEM_TEMP``, and exactly one of these names may occur
in an answer; rows spelling it differently are refused, not merged. Every row
must carry the fields of the time scheme and the temperature field under
exactly those names: a row without one (for example ``"M38 "`` instead of
``M38``) raises ``ValueError`` naming the field and the row positions, while a
``null`` value under the right name is a missing reading. A clock
alone (``11:00``), a date alone (``2024-01-01``) or a bare hour is never
completed with the run date or midnight. Every time must also fall, after
conversion to Asia/Seoul, on one of the requested days (``start_date`` to
``end_date`` inclusive); a stray row means the service answered another query,
so the whole answer is refused rather than trimmed. A measurement time may
occur only once in an answer, across all pages and compared as an instant
(``2024-01-01T00:00+09:00`` and ``2023-12-31T15:00Z`` are the same time): a
repeat, whether a page served again in any order or with numbers spelled
differently (``1`` and ``1.0``) or two readings for one hour, raises
``ValueError`` naming the time and the row positions, and nothing is cached.
Paging stops at the first page that holds a time already received (or one
repeated within that page), compared after the times are read as above, so
``2024-01-01T00:00+09:00`` and ``2023-12-31T15:00:00Z``, or the NIER hours
``"0"``, ``"00"`` and ``"0 "`` of one date, stop it; a page served again costs one
request whatever total count the service announces. Paging also stops at the
first page holding a time that cannot be read (incomplete, blank, outside the
supported window below, or a local time that does not exist), since the whole
answer is refused for it.

A row whose measurement time is missing, incomplete or cannot be read, a NIER
row whose date or hour field is blank (each is checked before they are joined,
so a blank hour is never read as midnight), a row outside the requested days,
or a KMA time that is not on the hour, raises ``ValueError`` naming the row
position instead of being dropped. A message lists at most five rows and counts
the rest (``..., row 4 (2023-12-31) and 1 more``); a row outside the requested
days is shown with its local date, and an off-hour KMA time with all its
fractional seconds, for example ``01:00:00.500``. The message about an
unreadable time names the field it was read from (KMA ``tm``; for NIER the
fields of the scheme, for example ``'msrDate' + 'msrTime'``), never the text
written in it.

Measurement times must lie in the supported window, from 1908-04-01 00:02:08
Asia/Seoul (+08:30, 1908-03-31T15:32:08Z) inclusive to 2100-01-01 00:00
Asia/Seoul (+09:00, 2099-12-31T15:00:00Z) exclusive. Before 1908-04-01
00:02:08 Seoul kept local mean time, and its offset differs between time-zone
databases (pytz, used by pandas 2: +08:28; zoneinfo, used by pandas 3:
+08:27:52), so a local time there cannot be placed at one instant
consistently, and a cache written under one pandas would be read back seconds,
or a day, apart under the other. From that instant on both use +08:30. The
window is under 192 years, so every difference of two times in it fits in
int64 nanoseconds. A time with an offset is compared by its UTC instant, a
time without one by its written wall clock. ``1908-04-01 00:00`` to
``00:02:07`` are outside: ``00:02:08`` is the first local time both pandas
place at the same instant (localizing ``00:00:00`` to ``00:00:07`` gives
+08:28 under pytz and NaT under zoneinfo, and ``00:00:08`` to ``00:02:07``
gives NaT under both). The check uses exact integers from the written date,
clock and offset before pandas converts anything, and a time outside the window is an
unreadable row, named as above, on pandas 2 and 3 alike. The requested
``start_date`` and ``end_date`` must lie from 1908-04-01 to 2099-12-31; a day
outside is a ``ValueError`` naming the argument, raised before any request or
cache lookup, so the first months of the Seoul station's record (1907-10 to
1908-03) can no longer be requested. ``start_date`` may be the same day as
``end_date`` (one day is requested) but not a later one; the days are compared
after the time of day is dropped, and a later start day is a ``ValueError``
naming both days, raised before any request or cache lookup.

A local time that does not exist or is ambiguous where the Seoul offset changes
(for example at the daylight-saving changes of 1987–1988, ``1987-05-10 02:30``
and ``1987-10-11 02:00``, or at the 30-minute change to +09:00,
``1912-01-01 00:00``, which exists under neither pandas) raises ``ValueError``
naming the row position with that local time.

KMA hours are placed on an hourly grid counted from the earliest row,
wherever it stands in the response; a KMA time on the local hour that is not a
whole number of hours after it (Seoul's offset moved by 30 minutes on
1912-01-01, 1954-03-21 and 1961-08-10) would fall off that grid, so it raises
``ValueError`` naming the row and its local time. A KMA answer in which
none of the rows has a ``tm`` time field raises ``ValueError`` saying so.
Nothing is cached when a loader raises, and nothing is returned or cached when
paging stopped at a repeated or unreadable time, even if the rows received so
far would otherwise build a frame. A cache file is written under a temporary
name in the cache directory and renamed when complete, so a write that fails
part-way (a full disk) leaves no cache file behind and the next call fetches
again. Cache files carry the format version in their name (``v10`` for KMA,
``v12`` for NIER); files of earlier versions are never read, because they may
hold answers the current checks refuse (a v9 or v11 file may hold a time
before the window placed by another time-zone database). The ``datetime``
field holds each instant in UTC (``2023-12-31 15:00:00+00:00`` for 2024-01-01
00:00 in Seoul); it is read back entry by entry as ISO 8601 and converted to
Asia/Seoul, so fractional seconds survive the round trip.

See the :doc:`../guides/user-guide` for the models and their results.
