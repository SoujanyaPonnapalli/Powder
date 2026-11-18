"""Pure source-preparation checks; no download, compile, or cloud calls."""
import importlib.util
import json
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "infra/tidb/prepare_election_build.py"
S = importlib.util.spec_from_file_location("prepare_election_build_under_test", P)
M = importlib.util.module_from_spec(S)
S.loader.exec_module(M)


def setup_sources(tmp_path, monkeypatch):
    tikv, raft = tmp_path / "tikv", tmp_path / "raft-rs"
    tikv.mkdir(); raft.mkdir()
    cargo = ('[patch.crates-io]\n'
             'raft = { git = "https://github.com/tikv/raft-rs", branch = "master" }\n'
             'raft-proto = { git = "https://github.com/tikv/raft-rs", branch = "master" }\n'
             'other = "unchanged"\n')
    (tikv / "Cargo.toml").write_text(cargo)
    source = f'source = "git+https://github.com/tikv/raft-rs?branch=master#{M.RAFT_SHA}"\n'
    (tikv / "Cargo.lock").write_text('name="raft"\n' + source + 'name="raft-proto"\n' + source)
    patch = tmp_path / "capture.patch"
    patch.write_text("synthetic unit patch only\n")
    calls = []

    def git(root, *args):
        calls.append((root, args))
        if args == ("rev-parse", "HEAD"):
            return M.TIKV_SHA if root == tikv else M.RAFT_SHA
        return ""

    monkeypatch.setattr(M, "git", git)
    return tikv, raft, patch, calls


def test_only_two_local_dependency_overrides_and_lock_sources_change(tmp_path, monkeypatch):
    tikv, raft, patch, calls = setup_sources(tmp_path, monkeypatch)
    result = M.prepare(tikv, raft, patch)
    text = (tikv / "Cargo.toml").read_text()
    assert 'raft = { path = "../raft-rs" }' in text
    assert 'raft-proto = { path = "../raft-rs/proto" }' in text
    assert 'other = "unchanged"' in text
    assert 'source =' not in (tikv / "Cargo.lock").read_text()
    assert result["cargo_before_sha256"] != result["cargo_after_sha256"]
    assert result["lock_before_sha256"] != result["lock_after_sha256"]
    assert any(args[:2] == ("apply", "--check") for _, args in calls)
    assert any(args[0] == "apply" and args[1] != "--check" for _, args in calls)
    json.dumps(result, allow_nan=False)


def test_revision_and_dirty_trees_are_rejected_before_edit(tmp_path, monkeypatch):
    tikv, raft, patch, calls = setup_sources(tmp_path, monkeypatch)
    original = (tikv / "Cargo.toml").read_bytes()
    monkeypatch.setattr(M, "git", lambda *_: "wrong-sha")
    with pytest.raises(ValueError, match="revisions"):
        M.prepare(tikv, raft, patch)
    assert (tikv / "Cargo.toml").read_bytes() == original

    def dirty(root, *args):
        if args == ("rev-parse", "HEAD"):
            return M.TIKV_SHA if root == tikv else M.RAFT_SHA
        return " M src/raft.rs"

    monkeypatch.setattr(M, "git", dirty)
    with pytest.raises(ValueError, match="clean source"):
        M.prepare(tikv, raft, patch)
    assert (tikv / "Cargo.toml").read_bytes() == original


def test_requires_the_expected_sibling_dependency_layout(tmp_path, monkeypatch):
    tikv, raft, patch, calls = setup_sources(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="sibling"):
        M.prepare(tikv, tmp_path / "other-raft", patch)
