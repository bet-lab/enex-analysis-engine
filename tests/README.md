# Deterministic contracts

The `Scientific contracts` workflow adds a scientific verification baseline;
it does not measure or claim a speed improvement over the documentation build.

Run the same installed-package environment and checks locally:

```sh
git submodule update --init --recursive
uv sync --locked --extra dev --no-editable
uv run --no-sync ruff check tests
uv run --no-sync ruff format --check tests
uv run --no-sync mypy --follow-imports=skip tests
uv run --no-sync pytest -q --durations=10 --junitxml=contracts.xml
```

The suite covers fixed-capacity electric-boiler steady snapshots, both output
forms, isolated installed TMHP imports, simulation-worker load transfer, Off
rows and totals, air-source heat-pump conservation and second-law contracts,
the ground-source alias, fan and pump curve domains, and the electric-heater
entropy and exergy ledgers.

Storage tanks and the tri-diagonal solver:

- `test_tank_electric.py`, `test_tank_gas.py`, `test_tank_solar_pv.py`: the
  shared storage-tank engine (`dynamic_context.StorageTankModel`) behind the
  electric, gas and hybrid boilers: per-row mass, energy and mixing-valve
  balances, destruction sum equal to the boundary balance, every destruction
  non-negative, stored exergy equal to the inventory change, results that do
  not depend on `dt` for schedules, and the PV and battery ledger rebuilt from
  the device columns. `tank_checks.py` holds the shared balance checks; it
  reads a missing column or NaN as an error, never as 0.
- `test_tank_review_fixes.py`, `test_tank_review_r2.py` … `test_tank_review_r8.py`:
  regression contracts for defects found while the engine was reviewed (input
  checks, makeup and valve rules, split steps, subsystem column ownership,
  number types).
- `test_tank_result_checks.py`: numbers the engine reads back or hands out at
  its edges (device results, the standalone step solve and thermostat, ledgers
  beyond the float range, masked schedules).
- `test_tank_draw_request.py`: the service-flow request of a step
  (`dV_mix_req`) must be finite and non-negative, in the standalone step solve
  and through the models.
- `test_tank_aggregated_values.py`: a value a step aggregation cannot read as a
  number names its column, rule and step; missing values stay missing, an
  overflow of a power column is judged on the values read, aggregates are
  float64, and a zero, negative or missing flow carries no weight.
- `test_dead_state_exergy.py`: the exergy of heat near the dead state (tank
  loss, collector loss, burner heat and exhaust) keeps its digits and its sign.
- `test_tank_helpers.py`, `test_gas_boiler_direct.py`: the collector and
  one-node tank helpers of `enex_functions`, and the tankless `GasBoiler`.
- `test_stratified_tank.py`: `StratifiedTankTDMA` construction, node
  conductances and the closed-loop energy balance.
- `test_tdma.py`: both off-diagonal conventions, input validation, the strict
  row dominance the solvers require and the error bound derived in
  `enex_analysis.tdma`.
- `test_docs_api_reference.py`: the committed API reference pages and the I/O
  guide name what the package provides (no removed name stays listed, the
  storage-tank sections describe `analyze_steady`/`analyze_dynamic`).

Interface and hygiene checks added with the `fix/interfaces-hygiene` change:

- `test_loader_credentials.py`, `test_loaders.py`: the KMA and NIER loaders hold
  no built-in key, raise before any request without one, flag and bound missing
  data, and use fake HTTP responses only (no service is contacted).
- `test_api_router.py`: the ASHPB route functions are called directly with
  scratch profile files (no server): explicit errors for unconfigured or absent
  data, volume-conserving re-binning of draw pulses, interval-end labels, and
  annual energy independent of the thinning phase. It needs the API libraries,
  which the `dev` extra includes; the module skips cleanly when `fastapi` is
  absent.
- `test_import_identity.py`: `tmhp.X` and `enex_analysis.tmhp.X` are one module
  object in either import order (nested subpackages included, via a synthetic
  one), with consistent `__name__`/`__spec__`/`__loader__`; a pickled class loads
  in a fresh interpreter and in a `spawn` pool started before the import;
  `importlib.reload` re-executes either name; reloading `enex_analysis` keeps one
  finder. All checked in fresh interpreters.
- `test_visualization_zero_values.py`: cycle plots keep real zero values.
- `test_docs_examples.py`: the Python blocks of the Quick Start, configuration
  page, documentation index, user guide and README are executed.

The numerical properties use deterministic Hypothesis examples. No managed
dependency is replaced by a fake, with two exceptions: the loaders' HTTP layer is a fake that serves hand-written responses, and one router test labels cumulative energy with a stand-in boiler. Pytest returns failure when it collects no
tests; missing embedded TMHP is an import failure, not a skip.

## Known limits found while adding coverage

- `simulate_ashp_step` used to assign an unused `Q_iu` attribute and read
  total keys the models never set (issue #15). It now passes `abs(load)` to
  `Q_r_int`, returns an Off row inside the 100 W deadband without evaluating
  the heat pump (every operating output, power, flow, ratio and exergy, is 0;
  inputs such as `T0`, `Q_r_max` and `COP_ref` and the derived temperatures
  keep their values), and maps `E_tot`, `X_in_tot` and `X_out_tot` to
  the model's compressor-plus-fan power, `X_in` and `X_out`. The worker tests
  pin that contract; `tests/test_ashp_contracts.py` pins the heat-pump energy,
  exergy, Off and idempotency contracts.
- The loader tests use hand-written responses shaped like the parser expects,
  not recorded service output; compatibility with the live KMA and NIER services
  is not verified, and no credential was used. KMA nighttime blanks are treated
  as zero irradiance only when the caller passes the station latitude and
  longitude; without them a blank stays missing.
- The router tests check how profiles are re-binned and how energy is summed and
  labeled. The heat-pump results themselves come from the TMHP model unchanged,
  and the cumulative energy is a rectangle sum of the per-step `E_tot`.
- The documentation examples are synthetic interface examples. The tests show
  that they run and print what the text says, not that the operating points are
  physically validated.
- When a different `tmhp` is already imported before `enex_analysis`, the package
  leaves it in place, keeps its vendored copy as `enex_analysis.tmhp`, and warns
  that the two copies' classes are distinct.

Existing results and tolerances were not relaxed to make a check pass. These checks run on pull requests and main pushes, but making
their check name required in branch protection is an owner decision.
