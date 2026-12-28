"""Offline checks of public data conventions. No survey records are required."""
from io import BytesIO
import json
from pathlib import Path
import runpy
from zipfile import ZipFile

import numpy as np
import pytest


DATA = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/download_data.py"))


def test_credit_rewards_nondefault_and_preserves_feature_order(tmp_path, monkeypatch):
    source = tmp_path / "credit.csv"
    source.write_text(",".join(["ID", *(f"X{i}" for i in range(1, 24)), "Y"]) + "\n", "utf8")
    raw = np.ones((30000, 21))
    raw[::2, -1] = 0
    original = raw.copy()

    def load(stream, delimiter, usecols):
        assert delimiter == "," and usecols == [1, *range(5, 25)]
        return raw

    monkeypatch.setattr(np, "loadtxt", load)
    features, y, g, group, meta = DATA["credit"](source)
    np.testing.assert_array_equal(y, 1 - original[:, -1])
    np.testing.assert_array_equal(raw, original)
    assert "non-default" in meta["target"] and group is None
    assert [k for k, v in zip(features, g.diagonal(), strict=True) if v] == [
        "utilization", "repayment_share"]


def test_duplicate_reduction_is_independent_of_targets_and_preserves_pairs():
    x = dict(history=[1, 1, 4, 4, 7], ratio=[0.2, 0.2, 0.1, 0.1, 0.4])
    y = np.arange(5)
    groups = y+41
    g = np.diag([0.0, 1.0])
    first, meta = DATA["prepare"](x, y, g, groups, {})
    swapped, _ = DATA["prepare"](x, 10-y, g, groups, {})
    assert meta["dropped_duplicates"] == 2
    assert first["X"].shape == (3, 2)
    assert np.unique(first["X"], axis=0).shape == (3, 2)
    np.testing.assert_array_equal(first["X"], swapped["X"])
    np.testing.assert_array_equal(first["y"], 10-swapped["y"])
    np.testing.assert_array_equal(first["group"], 41+first["y"])
    np.testing.assert_array_equal(first["manipulable"], [False, True])


@pytest.mark.parametrize("g", [np.diag([0, -1]), [[0, 2], [1, 1]], np.diag([1, np.inf])])
def test_malformed_cost_cannot_enter_a_benchmark(g):
    with pytest.raises(ValueError):
        DATA["prepare"](dict(age=[20], share=[0.05]), [100], g, None, {})


def test_acs_filter_household_sampling_and_state_separation():
    def archive(state):
        buf = BytesIO()
        text = "ST,SERIALNO,AGEP,PINCP,WKHP,PWGTP,SCHL,COW,MAR,JWMNP,OCCP\n"
        # Each disqualifying boundary has a distinct household.
        for row in ("A,31,101,40,1", "A,29,155,50,1", "B,16,900,22,1",
                    "C,30,100,32,1", "D,34,900,0,1", "E,49,400,6,0"):
            text += f"{state},{row},12,1,1,,4730\n"
        with ZipFile(buf, "w") as f:
            f.writestr(f"psam_p{state}.csv", text)
        buf.seek(0)
        return buf
    features, y, g, groups, meta = DATA["acs"](archive(41), archive(53))
    assert meta["eligible_people"] == 4 and meta["households"] == 2
    assert set(groups) == {41, 53} and set(y) <= {101, 155}
    assert "SERIALNO" not in features and "PINCP" not in features
    assert features["no_commute_record"].all()
    assert np.isfinite(features["commute_per_work_hour"]).all()
    assert np.count_nonzero(np.diag(g)) == 3


def test_cached_release_is_hash_checked_before_parsing():
    directory = Path(__file__).parent
    url = "https://example.invalid/" + Path(__file__).name
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        DATA["acquire"](directory, url, "0" * 64, None, offline=True)
    with pytest.raises(FileNotFoundError):
        DATA["acquire"](directory, url + ".absent", "0" * 64, None, offline=True)


def test_loader_never_writes_into_an_existing_run(tmp_path):
    (tmp_path / "protocol.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="experiment runs"):
        DATA["build"]("credit", tmp_path / "new", offline=True)
    assert not (tmp_path / "new").exists()


def test_prepared_data_conflict_and_reuse(tmp_path):
    prepared = tmp_path / "inputs"
    prepared.mkdir()
    matrix = tmp_path / "small.npz"
    meta = tmp_path / "small.json"
    saved = prepared / matrix.name
    sidecar = prepared / meta.name

    def store(val, version):
        np.savez_compressed(matrix, X=np.array([val]))
        report = dict(sha256=DATA["sha"](matrix), script_sha256=version, source="fixture")
        meta.write_text(json.dumps(report), encoding="utf8")
        return DATA["_store"](matrix, meta, prepared, report)

    first = store(2, "first")
    original = saved.read_bytes(), sidecar.read_bytes()
    assert store(2, "newer") == first
    with pytest.raises(ValueError, match="Prepared arrays changed"):
        store(3, "newer")
    assert (saved.read_bytes(), sidecar.read_bytes()) == original
    saved.write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="Conflicting"):
        store(2, "first")
    assert saved.read_bytes() == b"interrupted"
    assert sidecar.read_bytes() == original[1]


def test_unpaired_input_is_never_replaced(tmp_path):
    folder = tmp_path / "existing"
    folder.mkdir()
    (folder / "credit.npz").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="Incomplete"):
        DATA["_store"](tmp_path / "credit.npz", tmp_path / "credit.json", folder, {})
    assert (folder / "credit.npz").read_bytes() == b"unrelated"
