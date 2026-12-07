#!/usr/bin/env bash
# Billable: run ONLY after approval (docs/plans/figs-02-raft-election-spurious.md). v3: measured-scaled election model;
# the v2 Uniform-model run reproduces at commit 5652e7f.
# One 32-vCPU VM, a committed source snapshot, the approved 1x sweep, fetch, teardown.
# Reuses cpu_vm.sh but does not copy a Gurobi license (this study never runs an ILP).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export POWDER_CPU_REGION=${POWDER_CPU_REGION:-us-west-2}
export POWDER_CPU_TYPE=${POWDER_CPU_TYPE:-c7i.8xlarge}
export POWDER_CPU_HANDLE=${POWDER_CPU_HANDLE:-raft-election-1x-$(date -u +%Y%m%d-%H%M%S)}
export POWDER_CPU_MAX_MIN=${POWDER_CPU_MAX_MIN:-60}
export POWDER_CPU_STATE=${POWDER_CPU_STATE:-$HOME/.cache/powder/$POWDER_CPU_HANDLE.env}
LOGS=$ROOT/outputs/figs/whatif/election-timeout-v3-logs
vm() { bash "$ROOT/infra/cpu/cpu_vm.sh" "$@"; }

# Never tear down a resource set that predates this invocation.
if [[ -e $POWDER_CPU_STATE ]]; then
  printf 'Refusing existing VM state: %s\n' "$POWDER_CPU_STATE" >&2
  exit 1
fi
cd "$ROOT"
paths=(powder scripts/figs rust data/fault_library data/election_profiles tests/test_figs_election_timeout.py
       infra/cpu/election_timeout.sh pyproject.toml pytest.ini
       outputs/figs/deployments/rows/x1-rho1.json)
git diff --quiet HEAD -- "${paths[@]}" || { printf 'Commit study changes before uploading.\n' >&2; exit 1; }
git ls-files --error-unmatch tests/test_figs_election_timeout.py infra/cpu/election_timeout.sh >/dev/null
mkdir -p "$LOGS"
git rev-parse HEAD > "$LOGS/source-commit.txt"
printf '%s\n' "$POWDER_CPU_REGION" "$POWDER_CPU_TYPE" "$POWDER_CPU_HANDLE" > "$LOGS/vm-request.txt"

cleanup() {
  local result=$?
  trap - EXIT
  set +e
  if [[ -s $POWDER_CPU_STATE ]]; then
    # Preserve the exact owned resource IDs even if AWS deletion is delayed/fails.
    cp "$POWDER_CPU_STATE" "$LOGS/resources.env"
    if ! timeout --kill-after=10s 90s bash "$ROOT/infra/cpu/cpu_vm.sh" fetch outputs/figs/whatif; then
      printf 'Result fetch failed; check the run logs.\n' >&2
      result=1
    fi
    if ! timeout --kill-after=10s 5m bash "$ROOT/infra/cpu/cpu_vm.sh" down > "$LOGS/teardown.log" 2>&1; then
      printf 'Teardown failed; owned IDs are preserved in %s/resources.env\n' "$LOGS" >&2
      result=1
    fi
  fi
  exit "$result"
}
trap cleanup EXIT

vm up 2>&1 | tee "$LOGS/provision.log"
aws ec2 describe-instances --region "$POWDER_CPU_REGION" \
  --filters "Name=tag:Handle,Values=$POWDER_CPU_HANDLE" "Name=instance-state-name,Values=running" \
  --query 'Reservations[].Instances[].{InstanceId:InstanceId,Type:InstanceType,AZ:Placement.AvailabilityZone,ImageId:ImageId,LaunchTime:LaunchTime}' \
  --output json > "$LOGS/instance.json"
git archive --format=tar HEAD "${paths[@]}" | vm ssh 'mkdir -p powder-repo && tar -xf - -C powder-repo'
git rev-parse HEAD | vm ssh 'tee powder-repo/COMMIT >/dev/null'

vm ssh 'timeout --kill-after=10s 12m bash -se' <<'SETUP' 2>&1 | tee "$LOGS/setup.log"
sudo apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential python3-venv pkg-config
curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
. "$HOME/.cargo/env"
cd powder-repo
cargo build --locked --release --manifest-path rust/Cargo.toml
python3 -m venv .venv
.venv/bin/python -m pip -q install numpy==2.3.5 scipy==1.16.3 PyYAML==6.0.3 pytest==9.0.2
.venv/bin/python -m pytest -q tests/test_figs_election_timeout.py
SETUP

vm ssh 'bash -se' <<'RUN' 2>&1 | tee "$LOGS/remote-run.log"
set -o pipefail
cd powder-repo
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=outputs/figs/whatif
mkdir -p "$out/election-timeout-v3-logs"
logs=$out/election-timeout-v3-logs
python --version > "$logs/python.txt"
. "$HOME/.cargo/env"
rustc --version > "$logs/rustc.txt"
pip freeze > "$logs/python-requirements.txt"
sha256sum scripts/figs/election_timeout.py rust/target/release/powder-mc \
  data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz \
  outputs/figs/deployments/rows/x1-rho1.json > "$logs/checksums.txt"
args=(python scripts/figs/election_timeout.py
  --row outputs/figs/deployments/rows/x1-rho1.json --budget 0.5
  --timeouts-s 0.005 0.01 0.02 0.05 0.1 0.2 0.5 1 2 5 10 20 30 60
  --runs 500000 --horizon-h 24 --threads 32
  --stall-rates-per-h 0.041666666666666664 1 --stall-min-s 0.05 --stall-alpha 1.5
  --election-model measured-scaled --packet-loss 0.001 --output "$out/election_timeout-1x-measured-v3.json")
printf '%q ' "${args[@]}" > "$logs/command.txt"
printf '\n' >> "$logs/command.txt"
python - <<'PY'
import datetime, json, os, platform
from pathlib import Path
out = Path('outputs/figs/whatif')
record = {
    'source_commit': Path('COMMIT').read_text().strip(),
    'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'cpus': os.cpu_count(), 'platform': platform.platform(),
    'command': (out / 'election-timeout-v3-logs/command.txt').read_text().strip(),
    'sweep_wall_limit_s': 1800,
}
(out / 'election_timeout-1x-measured-v3-run.json').write_text(json.dumps(record, indent=2) + '\n')
PY
timeout --signal=TERM --kill-after=10s 30m "${args[@]}" 2>&1 | tee "$logs/sweep.log"
python - <<'PY'
import json, math
from pathlib import Path
out = Path('outputs/figs/whatif')
d = json.loads((out / 'election_timeout-1x-measured-v3.json').read_text())
assert d['runs'] == 500000 and d['horizon_h'] == 24 and len(d['timeouts_s']) == 14
assert d['timeouts_s'][0] == .005 and d['timeouts_s'][-1] == 60
assert set(d['deployments']) == {'1x'}
dep = d['deployments']['1x']
assert dep['rate_scale'] == 1 and dep['num_rsms'] == 50 and dep['unique_placements'] == 10
assert len(dep['per_placement']) == 140
assert d['scenarios']['low'] == {'rate_per_h': 1/24, 'x_m': .05, 'alpha': 1.5, 'max_s': None}
assert d['scenarios']['high'] == {**d['scenarios']['low'], 'rate_per_h': 1.0}
for r in dep['results']:
    assert 0 <= r['network']['high']['mean_availability'] <= r['network']['low']['mean_availability'] <= r['failure_only']['mean_availability'] <= 1
    for name in ('low', 'high'):
        v = r['network'][name]
        assert math.isfinite(v['nines']) and v['se'] >= 0
        assert v['availability_ci95'][0] <= v['mean_availability'] <= v['availability_ci95'][1]
meta = out / 'election_timeout-1x-measured-v3-run.json'
record = json.loads(meta.read_text())
record.update(seconds=d['seconds'], output_validation='passed')
meta.write_text(json.dumps(record, indent=2) + '\n')
print('Final output validation passed.')
PY
RUN
