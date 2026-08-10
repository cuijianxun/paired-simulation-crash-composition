import hashlib
import json

import pandas as pd
import pytest

from scripts.analyze_ngsim_external_validation import load_and_verify


def _write_fixture(tmp_path, rows):
    path = tmp_path / "ngsim.csv"
    manifest_path = tmp_path / "manifest.json"
    pd.DataFrame(rows).to_csv(path, index=False)
    manifest = {
        "row_count": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "start_global_time": 1_000,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest_path


def _row(*, global_time=1_000, local_y=10.0):
    return {
        "vehicle_id": 1,
        "frame_id": 1,
        "total_frames": 2,
        "global_time": global_time,
        "local_x": 1.0,
        "local_y": local_y,
        "v_length": 15.0,
        "v_width": 6.0,
        "v_class": 2,
        "v_vel": 30.0,
        "lane_id": 1,
        "preceding": 0,
        "space_headway": 20.0,
        "location": "us-101",
    }


def test_keep_first_exact_retains_one_identical_copy(tmp_path) -> None:
    rows = [_row(), _row(), _row(global_time=1_100, local_y=13.0)]
    path, manifest = _write_fixture(tmp_path, rows)
    data, _, integrity = load_and_verify(
        path, manifest, duplicate_mode="keep-first-exact"
    )
    assert len(data) == 2
    assert integrity["duplicate_rows_found"] == 2
    assert integrity["duplicate_keys_found"] == 1
    assert integrity["all_duplicate_key_rows_exact"] is True
    assert integrity["duplicate_rows_removed"] == 1


def test_keep_first_exact_rejects_conflicting_duplicate_key(tmp_path) -> None:
    rows = [_row(), _row(local_y=10.5)]
    path, manifest = _write_fixture(tmp_path, rows)
    with pytest.raises(ValueError, match="conflicting rows"):
        load_and_verify(path, manifest, duplicate_mode="keep-first-exact")


def test_exclude_all_preserves_fail_closed_reference_rule(tmp_path) -> None:
    rows = [_row(), _row(), _row(global_time=1_100, local_y=13.0)]
    path, manifest = _write_fixture(tmp_path, rows)
    data, _, integrity = load_and_verify(path, manifest, duplicate_mode="exclude-all")
    assert len(data) == 1
    assert integrity["duplicate_rows_removed"] == 2
