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
TMHP imports, and simulation-worker response labels and numerical-error rows.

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

- `TDMA` documents N-1 off-diagonals, but its only production caller creates
  padded N-element arrays. The tests use that caller's convention: `a[0]` and
  `c[-1]` are unused. This change does not correct the documented convention or
  claim support for compact N-1 inputs.
- `simulate_ashp_step` assigns `Q_iu`, while the real heat-pump classes consume
  `Q_r_int`. Thus a requested load of 0, 100, 5000, or -5000 W leaves the model
  at its default 6000 W load. Even an `Off` response can retain compressor
  power. The returned `E_tot`, `X_in_tot`, and `X_out_tot` also fall back to zero
  because the classes expose differently named totals. The worker tests pin
  response classification and its error envelope only; they do not validate
  requested physical load, Off energy, or those totals. Fixing the adapter's
  physical behavior requires a separate reviewed change.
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

The documentation workflow, scientific equations, input data, and tolerances
are unchanged. These checks run on pull requests and main pushes, but making
their check name required in branch protection is an owner decision.
