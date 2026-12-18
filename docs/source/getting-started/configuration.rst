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

A missing key raises ``MissingApiKeyError`` before any request is sent. Both
services take the key in the request URL, so a failed request is reported as
``ServiceConnectionError`` (transport failure or non-200 status; a
``ConnectionError``) or ``ServiceResponseError`` (a ``ValueError``: a service
error code, an unreadable body, a body that is not the expected JSON object, a
``totalCount`` that is not a whole number from 0 to 10,000,000 (``true`` and
``false`` are not counts), a partial answer whose rows do not add up to the
``totalCount`` of the first page, a page that reports a ``pageNo`` other than
the page requested, or a page whose rows repeat an earlier page; such an answer
is never returned or cached). Their messages name only the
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
than tab, CR and LF, a missing required column, an ambiguous temperature column,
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
``max_gap_hours`` apart is bridged, whatever rows come before it.

A measurement time must be a full date and clock time: ``YYYY-MM-DD HH:MM``
with optional seconds and fraction (``2024-01-01 13:00``,
``2024-01-01T13:00:00.5``), the date also as ``YYYY/MM/DD`` or ``YYYYMMDD``,
and an optional ``Z`` or ``±HH:MM`` offset (times with one are converted to
Asia/Seoul, times without one are Asia/Seoul wall-clock times; a column may not
mix the two). Each row is parsed on its own, so rows may differ in fraction and
offset spelling. NIER rows are read from ``msrDate`` plus an hour in
``msrTime``, from ``msr_dt`` as exactly twelve digits ``YYYYMMDDHHMM``, or from
a single field holding a full date and time. A clock
alone (``11:00``), a date alone (``2024-01-01``) or a bare hour is never
completed with the run date or midnight. Every time must also fall, after
conversion to Asia/Seoul, on one of the requested days (``start_date`` to
``end_date`` inclusive); a stray row means the service answered another query,
so the whole answer is refused rather than trimmed.

A row whose measurement time is missing, incomplete or cannot be read, a NIER
row whose date or hour field is blank (each is checked before they are joined,
so a blank hour is never read as midnight), a row outside the requested days,
or a KMA time that is not on the hour, raises ``ValueError`` naming the row
position instead of being dropped; so does a KMA answer in which no row has a
``tm`` time field. Nothing is cached when a loader raises. Cache files carry
the format version in their name (``v7`` for KMA, ``v8`` for NIER); files of earlier versions are never
read, because they may hold answers the current checks refuse. They are read
back with their times parsed as ISO 8601 entry by entry, so fractional seconds
survive the round trip.

See the :doc:`../guides/user-guide` for the models and their results.
