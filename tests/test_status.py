"""The status band of diagnose in NumPy: one case per reason, and the twin in diagnose_pixel."""

import numpy as np
import pytest

from topocorr import _reference as ref
from topocorr import status as st

# A pixel that passes every check: enough observations, a defined low share, a narrow bracket.
GOOD = {
    "n_obs": 60,
    "min_obs": 20,
    "share": 0.1,
    "observed_trend": 0.01,
    "share_low": 0.05,
    "share_high": 0.15,
}


def test_bits_are_distinct_powers_of_two_and_blocking_is_the_first_four():
    bits = list(st.STATUS.values())
    assert sorted(bits) == [2**k for k in range(8)]
    assert st.BLOCKING == st.FEW_OBS | st.NO_CURVE | st.SUN_BOTH_SIDES | st.NO_SHARE
    assert st.status_code(**GOOD) == 0
    assert st.assessable(0)


@pytest.mark.parametrize(
    ("change", "bit"),
    [
        ({"n_obs": 19}, st.FEW_OBS),
        ({"has_curve": False}, st.NO_CURVE),
        ({"sun_both_sides": True}, st.SUN_BOTH_SIDES),
        ({"share": np.nan}, st.NO_SHARE),
        ({"observed_trend": np.nan}, st.NO_SHARE),
        ({"fallback": True}, st.FALLBACK_CURVE),
        ({"zenith_outside_share": 0.11}, st.ZENITH_OUTSIDE),
        ({"share_high": 0.25}, st.UNSTABLE_C),
        ({"forest_loss": True}, st.FOREST_LOSS),
    ],
)
def test_each_reason_sets_its_own_bit(change, bit):
    assert st.status_code(**{**GOOD, **change}) == bit
    assert st.assessable(bit) == (bit & st.BLOCKING == 0)


def test_limits_and_interactions():
    assert st.status_code(**{**GOOD, "zenith_outside_share": 0.1}) == 0  # the limit itself passes
    # Few observations: no share test and no bracket test on top of it.
    few = st.status_code(**{**GOOD, "n_obs": 3, "share": np.nan, "share_high": 0.9})
    assert few == st.FEW_OBS
    # No trend (class 4): the bracket is not tested.
    assert st.status_code(**{**GOOD, "observed_trend": 0.0005, "share_high": 0.9}) == 0
    # Not assessable is never 0.
    for bit in (st.FEW_OBS, st.NO_CURVE, st.SUN_BOTH_SIDES, st.NO_SHARE):
        assert bit != 0 and not st.assessable(bit)


def test_bracket_classes():
    cross = st.bracket_crosses_class
    assert not cross(0.25, 0.45) and not cross(0.6, 2.0) and not cross(-0.15, 0.15)
    assert cross(0.15, 0.25) and cross(0.45, 0.55) and cross(-0.3, -0.1)
    assert cross(-0.1, 0.3)  # contains 0: reaches down to class 1
    assert not cross(np.nan, 0.3)
    got = cross(np.array([0.25, 0.15]), np.array([0.45, 0.25]))
    assert got.tolist() == [False, True]
    assert st.share_class(np.array([0.0, 0.2, 0.5, 0.51])).tolist() == [1, 2, 2, 3]


def test_arrays_broadcast():
    codes = st.status_code(
        n_obs=np.array([5, 40, 40]),
        min_obs=20,
        share=np.array([np.nan, 0.1, 0.1]),
        observed_trend=np.array([np.nan, 0.01, 0.01]),
        share_low=0.05,
        share_high=0.15,
        forest_loss=np.array([False, False, True]),
    )
    assert codes.tolist() == [st.FEW_OBS, 0, st.FOREST_LOSS]
    assert st.assessable(codes).tolist() == [False, True, True]


def test_decode():
    assert st.decode(st.FEW_OBS | st.UNSTABLE_C) == ["few_obs", "unstable_c"]
    for bad in (-1, 256):
        with pytest.raises(ValueError, match="not a status"):
            st.decode(bad)


# ---- the twin in diagnose_pixel ----

YEARS = 2000 + np.sort(np.random.default_rng(1).uniform(0, 12, 160))
SLOPE, ASPECT = 35.0, 330.0


def _pixel(drift, greening=0.0, n=None):
    years = YEARS if n is None else YEARS[:n]
    zen = 45 + 20 * np.cos(2 * np.pi * (years - 2000)) + drift * (years - years[0])
    azi = np.full(years.size, 150.0)
    ci = ref.cos_i(zen, azi, np.full(years.size, SLOPE), np.full(years.size, ASPECT))
    veg = 1 + greening * (years - years[0])
    c = {"nir": np.full(years.size, 0.25), "red": np.full(years.size, 0.05)}
    bands = {
        "nir": 0.30 * veg * ref.illumination_factor(ci, zen, c["nir"]),
        "red": 0.04 * ref.illumination_factor(ci, zen, c["red"]),
    }
    return years, bands, ci, zen, c


def test_diagnose_pixel_keeps_its_0_1_results_and_adds_status():
    years, bands, ci, zen, c = _pixel(-0.8)
    old = ref.diagnose_pixel(years, bands, ci, zen, c)
    assert old["risk_class"] == 3 and old["status"] == 0 and old["n_obs"] == int((ci > 0).sum())
    assert np.isnan(old["share_low"]) and np.isnan(old["share_high"])


def test_diagnose_pixel_bracket_contains_the_share_and_flags_a_wide_one():
    years, bands, ci, zen, c = _pixel(-0.8, greening=-0.02)  # medium share, 0.27
    narrow = {b: v * 1.02 for b, v in c.items()}, {b: v * 0.98 for b, v in c.items()}
    out = ref.diagnose_pixel(years, bands, ci, zen, c, c_low=narrow[0], c_high=narrow[1])
    assert out["share_low"] <= out["drift_share"] <= out["share_high"]
    assert out["share_high"] - out["share_low"] < 0.1
    wide = {b: v * 0 for b, v in c.items()}, {b: v * 4 for b, v in c.items()}
    out = ref.diagnose_pixel(years, bands, ci, zen, c, c_low=wide[0], c_high=wide[1])
    assert out["status"] & st.UNSTABLE_C


def test_diagnose_pixel_status_reasons():
    years, bands, ci, zen, c = _pixel(-0.8)
    cut = (
        {k: v[:30] for k, v in bands.items()},
        ci[:30],
        zen[:30],
        {k: v[:30] for k, v in c.items()},
    )
    few = ref.diagnose_pixel(years[:30], *cut, min_obs=40)
    assert few["risk_class"] == 0 and few["status"] == st.FEW_OBS
    rng = (float(zen.min()) + 5, float(zen.max()))
    out = ref.diagnose_pixel(
        years, bands, ci, zen, c, zenith_range={"nir": rng, "red": rng}, fallback=True,
        sun_both_sides=True, forest_loss=True, has_curve=True,
    )  # fmt: skip
    assert st.decode(out["status"]) == [
        "sun_both_sides",
        "fallback_curve",
        "zenith_outside",
        "forest_loss",
    ]
    assert out["risk_class"] == 3  # risk_class is not changed by the status
    flat = {"nir": np.full(years.size, 0.3), "red": np.full(years.size, 0.04)}
    none = ref.diagnose_pixel(years, flat, ci, zen, c, has_curve=False)
    assert none["status"] & st.NO_CURVE
