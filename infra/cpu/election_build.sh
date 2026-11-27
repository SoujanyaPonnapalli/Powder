#!/usr/bin/env bash
# Bounded timing-only TiKV build, charged to the approved $60 calibration budget.
# Fetch artifacts and tear down BEFORE the measurement fleet is launched.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export POWDER_CPU_REGION=us-west-2 POWDER_CPU_TYPE=m7i.8xlarge POWDER_CPU_MAX_MIN=135 POWDER_CPU_DISK_GB=200
export POWDER_CPU_HANDLE=${POWDER_CPU_HANDLE:-election-build-$(date -u +%Y%m%d-%H%M%S)}
[[ $POWDER_CPU_HANDLE =~ ^[a-z0-9-]+$ ]] || { printf 'invalid build handle\n' >&2; exit 2; }
export POWDER_CPU_STATE=$HOME/.cache/powder/$POWDER_CPU_HANDLE.env
[[ ! -e $POWDER_CPU_STATE ]] || { printf 'Refusing pre-existing build state\n' >&2; exit 1; }
OUTREL=outputs/tidb/$POWDER_CPU_HANDLE
OUT=$ROOT/$OUTREL
[[ ! -e $OUT ]] || { printf 'Refusing pre-existing build output\n' >&2; exit 1; }
cd "$ROOT"
paths=(infra/tidb/build_election_tikv.sh infra/tidb/prepare_election_build.py
       infra/tidb/patches/raft-election-file-timing.patch)
git diff --quiet HEAD -- "${paths[@]}" || { printf 'Commit build inputs first\n' >&2; exit 1; }
git ls-files --error-unmatch "${paths[@]}" >/dev/null
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/driver-commit.txt"
printf '%s\n' '{"type":"m7i.8xlarge","region":"us-west-2","usd_per_hour_quote":1.6128,"build_limit_s":7200,"termination_backstop_min":135,"reserved_budget_usd":4.50}' > "$OUT/budget.json"
vm() { bash "$ROOT/infra/cpu/cpu_vm.sh" "$@"; }
cleanup() {
  local result=$?
  trap - EXIT
  set +e
  if [[ -s $POWDER_CPU_STATE ]]; then
    cp "$POWDER_CPU_STATE" "$OUT/resources.env"
    if ! timeout --kill-after=10s 5m bash "$ROOT/infra/cpu/cpu_vm.sh" fetch "$OUTREL"; then
      printf 'Build artifact/log fetch failed\n' >&2
      result=1
    fi
    if ! timeout --kill-after=10s 5m bash "$ROOT/infra/cpu/cpu_vm.sh" down > "$OUT/teardown.log" 2>&1; then
      printf 'Build teardown failed; preserve owned IDs in %s\n' "$OUT/resources.env" >&2
      result=1
    fi
  fi
  exit "$result"
}
trap cleanup EXIT
vm up 2>&1 | tee "$OUT/provision.log"
aws ec2 describe-instances --region "$POWDER_CPU_REGION" \
  --filters "Name=tag:Handle,Values=$POWDER_CPU_HANDLE" "Name=instance-state-name,Values=running" \
  --query 'Reservations[].Instances[].{InstanceId:InstanceId,Type:InstanceType,LaunchTime:LaunchTime,AZ:Placement.AvailabilityZone}' \
  --output json > "$OUT/instance.json"
git archive --format=tar HEAD "${paths[@]}" | vm ssh 'mkdir -p powder-repo && tar -xf - -C powder-repo'
vm ssh "mkdir -p powder-repo/$OUTREL; POWDER_ELECTION_BUILD_OUT=\$HOME/powder-repo/$OUTREL timeout --signal=TERM --kill-after=15s 120m bash powder-repo/infra/tidb/build_election_tikv.sh > powder-repo/$OUTREL/build.log 2>&1"
printf 'Build finished. EXIT cleanup will fetch artifacts and tear down.\n'
