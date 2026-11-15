"""Tests for exhaustive geographic partitions and volume-invariant shares."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_transit_coverage import coverage_class, pair_class_ids, summarize_shares


def test_coverage_threshold_and_special_groups():
    np.testing.assert_array_equal(
        coverage_class(np.array([0.5, 0.499, 1, 0.8]), np.array([1, 2, 15, 20])),
        [0, 1, 2, 2],
    )
    with pytest.raises(ValueError):
        coverage_class(np.array([1.1]), np.array([1]))


def test_every_od_pair_in_exactly_one_class():
    np.testing.assert_array_equal(pair_class_ids(np.array([0, 1, 2])),
                                  [[0, 1, 4], [2, 3, 4], [4, 4, 4]])


def test_shares_conserve_mass_and_ignore_common_volume_multiplier():
    a = np.arange(1, 10, dtype=float).reshape(3, 3)
    p = np.flip(a, axis=0).copy()
    classes = np.array([0, 1, 2])
    rows = summarize_shares(a, p, classes)
    scaled = summarize_shares(a * 3, p * 7, classes)
    assert sum(r["actual"] for r in rows) == a.sum()
    assert sum(r["predicted"] for r in rows) == p.sum()
    assert sum(r["actual_share_percent"] for r in rows) == pytest.approx(100)
    assert sum(r["share_gap_pp"] for r in rows) == pytest.approx(0)
    np.testing.assert_allclose([r["share_gap_pp"] for r in rows],
                               [r["share_gap_pp"] for r in scaled])


def test_non_airport_normalization_excludes_only_declared_pairs():
    a = np.ones((3, 3))
    p = a.copy()
    p[2, :] = 100
    p[:, 2] = 100
    rows = summarize_shares(a, p, np.array([0, 1, 2]), exclude_special=True)
    assert len(rows) == 4
    assert sum(r["actual"] for r in rows) == 4
    assert all(r["actual_denominator"] == 4 for r in rows)
    assert all(r["share_gap_pp"] == 0 for r in rows)


def test_invalid_counts_are_rejected():
    with pytest.raises(ValueError):
        summarize_shares(np.zeros((2, 2)), np.ones((2, 2)), np.array([0, 1]))
    with pytest.raises(ValueError):
        summarize_shares(-np.ones((2, 2)), np.ones((2, 2)), np.array([0, 1]))
