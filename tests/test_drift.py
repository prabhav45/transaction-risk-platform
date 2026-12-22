import numpy as np
import pandas as pd
import pytest

from riskplatform import drift


def test_psi_is_zero_for_identical_shares_and_grows_with_change():
    a = np.array([0.25, 0.25, 0.25, 0.25])
    assert drift.psi(a, a) == pytest.approx(0)
    small = drift.psi(a, np.array([0.30, 0.20, 0.25, 0.25]))
    large = drift.psi(a, np.array([0.70, 0.10, 0.10, 0.10]))
    assert 0 < small < drift.WATCH < drift.DRIFT < large


def test_psi_hand_checked():
    # (0.5-0.25)*ln(2) + (0.5-0.75)*ln(2/3)
    expected = 0.25 * np.log(2) - 0.25 * np.log(2 / 3)
    assert drift.psi(np.array([0.25, 0.75]), np.array([0.5, 0.5])) == pytest.approx(expected)


def test_same_distribution_is_stable_and_shift_is_drift():
    rng = np.random.default_rng(0)
    train = pd.Series(rng.normal(0, 1, 20_000))
    profile = drift.numeric_profile(train)
    same = drift.numeric_shares(pd.Series(rng.normal(0, 1, 20_000)), profile["edges"])
    shifted = drift.numeric_shares(pd.Series(rng.normal(1, 1, 20_000)), profile["edges"])
    assert drift.level(drift.psi(np.array(profile["expected"]), same)) == "ok"
    assert drift.level(drift.psi(np.array(profile["expected"]), shifted)) == "drift"


def test_more_missing_values_count_as_drift():
    train = pd.Series([1.0, 2.0, 3.0, 4.0] * 250 + [None] * 100)
    profile = drift.numeric_profile(train)
    mostly_missing = pd.Series([1.0] * 100 + [None] * 900)
    shares = drift.numeric_shares(mostly_missing, profile["edges"])
    assert shares[-1] == pytest.approx(0.9)          # the last bucket is "missing"
    assert drift.psi(np.array(profile["expected"]), shares) > drift.DRIFT


def test_counts_with_many_zeros_do_not_break_buckets():
    train = pd.Series([0] * 900 + [1] * 80 + [5] * 20, dtype=float)
    profile = drift.numeric_profile(train)
    assert profile["edges"] == sorted(set(profile["edges"]))    # no repeated edges
    assert sum(profile["expected"]) == pytest.approx(1)


def test_new_category_goes_to_other():
    expected, actual = drift.categorical_shares(
        pd.Series(["ACH", "Wire", "Bitcoin", "Bitcoin"]), {"ACH": 0.5, "Wire": 0.5}
    )
    assert list(expected) == [0.5, 0.5, 0.0]
    assert list(actual) == [0.25, 0.25, 0.5]
    assert drift.psi(expected, actual) > drift.DRIFT


def test_compare_uses_every_reference_column():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(0, 1, 1000), "kind": rng.choice(["a", "b"], 1000)})
    reference = {"x": drift.numeric_profile(df["x"]), "kind": drift.categorical_profile(df["kind"])}
    values = drift.compare(df, reference)
    assert set(values) == {"x", "kind"}
    assert all(v == pytest.approx(0, abs=1e-9) for v in values.values())
