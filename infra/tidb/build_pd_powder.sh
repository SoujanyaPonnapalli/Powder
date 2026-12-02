#!/usr/bin/env bash
# Build Powder's patched PD (docs/plans/tidb-pd-gradient-live.md §3) reproducibly.
#
#   bash infra/tidb/build_pd_powder.sh [--skip-tests]
#
# Exports the pinned PD commit from the clean third_party/pd submodule into a temporary tree (the submodule itself is
# never modified), applies infra/tidb/patches/pd-powder-gradients.patch, checks that the Go test fixture equals the
# repo's tests/fixtures/powder (the cross-language check), runs the Powder Go tests, and builds pd-server with the
# same version stamps as the release (PDReleaseVersion from third_party/tidb/VERSIONS) and `without_dashboard` (the
# embedded TiDB Dashboard UI is not on the data path; its assets need a separate npm build). Output:
#   outputs/tidb/pd-builds/<stamp>/pd-server, pd-powder-<sha12>.tar.gz (for `tiup cluster patch -R pd`), build.json
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PD_SRC="$ROOT/third_party/pd"
[[ -d "$PD_SRC/.git" || -f "$PD_SRC/.git" ]] || PD_SRC="$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)/../third_party/pd"
PATCH="$HERE/patches/pd-powder-gradients.patch"
BASE=4ecadf2f59e4fa04fe0e611c6d7808e8b1806ce7
GO="${GO:-$HOME/.cache/powder/go-root/go/bin/go}"
RUN_TESTS=1
[[ "${1:-}" == "--skip-tests" ]] && RUN_TESTS=0

[[ -x "$GO" ]] || GO=$(command -v go) || { echo "no Go toolchain (set GO=...)" >&2; exit 1; }
[[ "$(git -C "$PD_SRC" rev-parse HEAD)" == "$BASE" ]] || { echo "PD must be checked out at $BASE" >&2; exit 1; }
[[ -z "$(git -C "$PD_SRC" status --porcelain)" ]] || { echo "PD checkout has local changes" >&2; exit 1; }
want_go=$(awk '/^go /{print $2}' "$PD_SRC/go.mod")
have_go=$("$GO" env GOVERSION | sed 's/^go//')
[[ "$have_go" == "$want_go" ]] || { echo "PD needs Go $want_go, found $have_go" >&2; exit 1; }
RELEASE=$(awk '$1=="pd"{print $2}' "$ROOT/third_party/tidb/VERSIONS")

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$ROOT/outputs/tidb/pd-builds/$STAMP"
TREE=$(mktemp -d)
trap 'rm -rf "$TREE"' EXIT
mkdir -p "$OUT"
git -C "$PD_SRC" archive "$BASE" | tar -x -C "$TREE"
git -C "$TREE" init -q && git -C "$TREE" apply "$PATCH"
for f in gradient_table.json expected_rankings.json; do
  cmp -s "$ROOT/tests/fixtures/powder/$f" "$TREE/pkg/schedule/powder/testdata/$f" ||
    { echo "Go fixture $f differs from tests/fixtures/powder (regenerate the patch)" >&2; exit 1; }
done

cd "$TREE"
export GOFLAGS=-mod=mod CGO_ENABLED=1
if [[ $RUN_TESTS == 1 ]]; then
  # The skipped tests need PD's failpoints (`make failpoint-enable`) and fail the same way on unmodified PD.
  "$GO" test -tags without_dashboard -skip 'TestPersistFail|TestEvictSlowStoreTestSuite|TestEvictSlowStoreBatch|TestEvictSlowTrendTestSuite' \
    ./pkg/schedule/powder/ ./pkg/schedule/checker/ ./pkg/schedule/filter/ \
    ./pkg/schedule/schedulers/ ./pkg/schedule/config/ ./server/config/ ./pkg/mcs/scheduling/server/config/ \
    | tee "$OUT/go-test.txt"
  "$GO" test -tags without_dashboard ./server/api/ -run TestPowder | tee -a "$OUT/go-test.txt"
fi
PATCH_SHA=$(sha256sum "$PATCH" | cut -d' ' -f1)
LDFLAGS="-X github.com/tikv/pd/pkg/versioninfo.PDReleaseVersion=$RELEASE"
LDFLAGS+=" -X github.com/tikv/pd/pkg/versioninfo.PDGitHash=$BASE-powder-${PATCH_SHA:0:12}"
LDFLAGS+=" -X github.com/tikv/pd/pkg/versioninfo.PDGitBranch=powder-gradients"
LDFLAGS+=" -X 'github.com/tikv/pd/pkg/versioninfo.PDBuildTS=$STAMP'"
LDFLAGS+=" -X github.com/tikv/pd/pkg/versioninfo.PDEdition=Community"
"$GO" build -trimpath -tags without_dashboard -ldflags "$LDFLAGS" -o "$OUT/pd-server" ./cmd/pd-server
BIN_SHA=$(sha256sum "$OUT/pd-server" | cut -d' ' -f1)
tar -C "$OUT" -czf "$OUT/pd-powder-${BIN_SHA:0:12}.tar.gz" pd-server
cat > "$OUT/build.json" <<JSON
{"pd_commit": "$BASE", "release_version": "$RELEASE", "patch_sha256": "$PATCH_SHA",
 "binary_sha256": "$BIN_SHA", "tarball": "pd-powder-${BIN_SHA:0:12}.tar.gz", "go": "$have_go",
 "tags": "without_dashboard", "tests_run": $RUN_TESTS, "built_at": "$STAMP"}
JSON
echo "$OUT"
