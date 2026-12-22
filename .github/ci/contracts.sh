#!/usr/bin/env bash
# Run inside the environment installed by the job, without re-resolving it.
set -euo pipefail

expected=${1:?expected Python major.minor}
shift
python=.venv/bin/python
"$python" -VV
test "$("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = "$expected"
pin=$(git rev-parse HEAD:src/enex_analysis/tmhp)
actual=$(git -C src/enex_analysis/tmhp rev-parse HEAD)
echo "TMHP checkout $actual, expected $pin"
test "$actual" = "$pin"
uv pip freeze --python "$python"
uv pip check --python "$python"

"$python" -m pytest -q -rs --durations=10 --junitxml=contracts.xml "$@"
"$python" - <<'PY'
from xml.etree import ElementTree

report = ElementTree.parse("contracts.xml")
cases = report.findall(".//testcase")
if not cases or report.find(".//skipped") is not None:
    raise SystemExit("Expected a nonempty run with no skips")

# Keep each integration path active, including permission checks that can
# silently disappear when tests run as a privileged user.
required = {
    "test_cooling_flow_near_fan_maximum_is_solved_from_the_energy_balance",
    "test_compressor_power_follows_the_requested_load",
    "test_embedded_tmhp_imports_in_isolated_interpreter",
    "test_cycle_diagram_route_draws_an_operating_point",
    "test_unreadable_profile_file_is_a_422_naming_only_the_file",
    "test_annual_file_in_inaccessible_directory_is_422",
    "test_annual_file_without_read_permission_is_422",
    "test_annual_route_with_missing_file_is_404",
}
missing = required - {case.attrib["name"] for case in cases}
if missing:
    raise SystemExit(f"Missing contracts: {sorted(missing)}")
PY
