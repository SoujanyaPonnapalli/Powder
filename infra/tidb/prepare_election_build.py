#!/usr/bin/env python3
"""Prepare isolated pinned sources for the one-call-site election timestamp hook.

No package-cache edits, source upgrades or official artifact-pin changes. Invoke
with Python -I from trusted code, passing the two fresh source directories.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

TIKV_SHA = "a1fdd6a59bb9c8a282c15677e1894501a52425cf"
RAFT_SHA = "ad13f3d90780f53aea2488c6a4b76c0d334bf136"
ROOT = Path(__file__).resolve().parents[2]


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, text=True, capture_output=True).stdout.strip()


def prepare(tikv: Path, raft: Path, patch: Path) -> dict:
    if raft != tikv.parent / "raft-rs":
        raise ValueError("the Raft tree must be the sibling directory named raft-rs")
    if git(tikv, "rev-parse", "HEAD") != TIKV_SHA or git(raft, "rev-parse", "HEAD") != RAFT_SHA:
        raise ValueError("source revisions do not match the official pinned binaries")
    if git(tikv, "status", "--porcelain") or git(raft, "status", "--porcelain"):
        raise ValueError("prepare requires fresh clean source trees; never modify a shared package cache")
    git(raft, "apply", "--check", str(patch.resolve()))
    git(raft, "apply", str(patch.resolve()))
    cargo = tikv / "Cargo.toml"
    original_cargo = cargo.read_text()
    modified = original_cargo
    for package, suffix in (("raft", ""), ("raft-proto", "/proto")):
        old = f'{package} = {{ git = "https://github.com/tikv/raft-rs", branch = "master" }}'
        new = f'{package} = {{ path = "../raft-rs{suffix}" }}'
        if modified.count(old) != 1:
            raise ValueError(f"unexpected upstream {package} override")
        modified = modified.replace(old, new)
    lock = tikv / "Cargo.lock"
    original_lock = lock.read_text()
    line = f'source = "git+https://github.com/tikv/raft-rs?branch=master#{RAFT_SHA}"\n'
    if original_lock.count(line) != 2:
        raise ValueError("unexpected Raft lockfile entries")
    modified_lock = original_lock.replace(line, "")
    cargo.write_text(modified)
    lock.write_text(modified_lock)
    sha = lambda data: hashlib.sha256(data).hexdigest()
    return {
        "tikv_revision": TIKV_SHA, "raft_revision": RAFT_SHA,
        "instrumentation": "one post-Leader-assignment file-capture call; no logger/consensus changes",
        "patch_sha256": sha(patch.read_bytes()),
        "cargo_before_sha256": sha(original_cargo.encode()), "cargo_after_sha256": sha(modified.encode()),
        "lock_before_sha256": sha(original_lock.encode()), "lock_after_sha256": sha(modified_lock.encode()),
        "trace_format": "peer_id,term,wall_ns,mono_before_ns,mono_after_ns",
        "trace_directory_env": "POWDER_ELECTION_TRACE_DIR", "trace_files": "leader-<pid>.csv",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tikv", type=Path, required=True)
    ap.add_argument("--raft", type=Path, required=True)
    ap.add_argument("--patch", type=Path, default=ROOT / "infra/tidb/patches/raft-election-file-timing.patch")
    ap.add_argument("--manifest", type=Path, required=True)
    a = ap.parse_args(argv)
    record = prepare(a.tikv.resolve(), a.raft.resolve(), a.patch.resolve())
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
