#!/usr/bin/env bash
# Run ON the bounded build VM. No cloud calls. Caller owns the 120-minute timeout.
# Sources each get a new directory, separate from the trusted scripts/output.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SOURCE=${POWDER_ELECTION_SOURCE:-$HOME/tikv-election-source}
OUT=${POWDER_ELECTION_BUILD_OUT:-$ROOT/outputs/tidb/election-build}
[[ ! -e $SOURCE ]] || { printf 'Refusing existing source directory: %s\n' "$SOURCE" >&2; exit 1; }
mkdir -p "$SOURCE" "$OUT"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get -qq update
sudo apt-get -qq install -y build-essential cmake clang libclang-dev llvm-dev lld pkg-config \
  protobuf-compiler libssl-dev libunwind-dev zlib1g-dev libbz2-dev libzstd-dev liblz4-dev \
  libsnappy-dev python3 python-is-python3 curl git perl
curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
. "$HOME/.cargo/env"
rustup toolchain install nightly-2026-01-30 --profile minimal --component rust-src --component rustfmt \
  --component clippy --component rust-analyzer
export RUSTUP_TOOLCHAIN=nightly-2026-01-30
rustc --version > "$OUT/rustc.txt"
clang --version > "$OUT/clang.txt"
c++ --version > "$OUT/cxx.txt"
# Legacy bundled Abseil relied on transitive integer-type includes removed by
# modern libstdc++. This only supplies the missing standard declarations.
export CXXFLAGS="${CXXFLAGS:-} -include cstdint"
printf '%s\n' "$CXXFLAGS" > "$OUT/cxxflags.txt"
git clone --depth 1 --branch v8.5.8 --filter=blob:none https://github.com/tikv/tikv.git "$SOURCE/tikv"
git clone --filter=blob:none --no-checkout https://github.com/tikv/raft-rs.git "$SOURCE/raft-rs"
git -C "$SOURCE/raft-rs" checkout ad13f3d90780f53aea2488c6a4b76c0d334bf136
python3 -I "$ROOT/infra/tidb/prepare_election_build.py" --tikv "$SOURCE/tikv" --raft "$SOURCE/raft-rs" \
  --patch "$ROOT/infra/tidb/patches/raft-election-file-timing.patch" --manifest "$OUT/source.json"
cp "$ROOT/infra/tidb/patches/raft-election-file-timing.patch" "$OUT/raft-election-file-timing.patch"
git -C "$SOURCE/tikv" diff HEAD -- Cargo.toml Cargo.lock > "$OUT/dependency-override.patch"
export CARGO_BUILD_JOBS=${POWDER_ELECTION_BUILD_JOBS:-16}
# Distribution profile/features and pinned compiler, only the server binary needed.
# Cargo --locked verifies that the only lockfile change is our local source override.
make -C "$SOURCE/tikv" x-build-dist TIKV_PROFILE=dist_release X_PACKAGE=tikv-server CARGO_ARGS=--locked
objcopy --compress-debug-sections=zlib-gnu "$SOURCE/tikv/target/release/tikv-server"
cp "$SOURCE/tikv/target/release/tikv-server" "$OUT/tikv-server"
"$OUT/tikv-server" --version > "$OUT/version.txt"
cp "$SOURCE/tikv/Cargo.lock" "$OUT/Cargo.lock"
sha256sum "$OUT/tikv-server" "$OUT/raft-election-file-timing.patch" "$OUT/Cargo.lock" > "$OUT/checksums.txt"
printf 'Instrumented binary built; no election measurements have been collected.\n'
