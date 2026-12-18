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
forms, padded-N TDMA systems against `numpy.linalg.solve`, isolated installed
TMHP imports, simulation-worker load transfer, Off rows and totals, air-source
heat-pump conservation and second-law contracts, the ground-source alias,
fan and pump curve domains, and the electric-heater entropy and exergy
ledgers.
The numerical properties use deterministic Hypothesis examples. No managed
dependency is replaced by a fake. Pytest returns failure when it collects no
tests; missing embedded TMHP is an import failure, not a skip.

## Known limits found while adding coverage

- `TDMA` documents N-1 off-diagonals, but its only production caller creates
  padded N-element arrays. The tests use that caller's convention: `a[0]` and
  `c[-1]` are unused. This change does not correct the documented convention or
  claim support for compact N-1 inputs.
- `simulate_ashp_step` used to assign an unused `Q_iu` attribute and read
  total keys the models never set (issue #15). It now passes `abs(load)` to
  `Q_r_int`, returns an Off row inside the 100 W deadband without evaluating
  the heat pump (every operating output, power, flow, ratio and exergy, is 0;
  inputs such as `T0`, `Q_r_max` and `COP_ref` and the derived temperatures
  keep their values), and maps `E_tot`, `X_in_tot` and `X_out_tot` to
  the model's compressor-plus-fan power, `X_in` and `X_out`. The worker tests
  pin that contract; `tests/test_ashp_contracts.py` pins the heat-pump energy,
  exergy, Off and idempotency contracts.

Existing results and tolerances were not relaxed to make a check pass. These checks run on pull requests and main pushes, but making
their check name required in branch protection is an owner decision.
