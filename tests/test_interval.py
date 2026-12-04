"""block_interval(): the spatial block bootstrap of the west-minus-east drift contrast (NumPy)."""

import numpy as np
import pytest
from test_compare import _tables

import topocorr
from topocorr import _reference as ref
from topocorr import interval as iv
from topocorr.comparison import _arrays
from topocorr.stack import StackModel

BLOCKS = 12


@pytest.fixture(scope="module")
def tables():
    return _tables(drift=2.0, seed=1)


def _blocks(t, n=BLOCKS):
    return (np.arange(t["points"]["pid"].size) * 7) % n  # interleaved, every block has W and E


def test_block_sums_add_up_to_the_full_sums(tables):
    a = _arrays(tables)
    model = tables["model"]
    fit = iv._fit_points(a, model)
    codes = [c for c in model.codes if iv._is_tree(model, c)]
    by_block = iv._block_sums(a, fit, _blocks(tables), codes, ["nir", "red"])
    whole = iv._block_sums(a, fit, np.zeros(fit.size, dtype=int), codes, ["nir", "red"])
    np.testing.assert_allclose(by_block.sum(axis=0), whole[0], rtol=1e-12, atol=1e-9)


def test_vectorised_trend_steps_match_the_reference():
    rng = np.random.default_rng(5)
    years = 2000 + np.sort(rng.uniform(0, 12, 70))
    values = 0.02 * (years - 2000)[:, None] + 0.1 * np.sin(2 * np.pi * years)[:, None]
    values = values + rng.normal(0, 0.01, (70, 9))
    ok = rng.uniform(size=values.shape) > 0.2
    ds = iv._deseasonalised(years, values, ok, 2)
    ts = iv._theil_sen(years, ds, chunk=4)
    for k in range(values.shape[1]):
        use = ok[:, k]
        expected = ref.deseasonalise(years[use], values[use, k], 2)
        np.testing.assert_allclose(ds[use, k], expected, atol=1e-10)
        assert ts[k] == pytest.approx(ref.theil_sen(years[use], expected), abs=1e-12)


def test_weighted_median():
    assert iv._weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert iv._weighted_median(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 1.0])) == 2.5
    assert iv._weighted_median(np.array([1.0, 2.0, 3.0]), np.array([3.0, 1.0, 0.0])) == 1.0


def test_interval_holds_the_estimate_and_the_true_curve_value(tables):
    out = topocorr.block_interval(tables, blocks=_blocks(tables), n_boot=49, max_points=200)
    est, lo, hi = out["estimate"], out["low"], out["high"]
    for k in ("observed", "drift"):
        assert lo[k] <= est[k] <= hi[k], k
    # the tables were made with the saved model's curves, so its contrast is the truth here
    assert out["saved_model"]["drift_inside"] is True
    assert abs(out["saved_model"]["drift_minus_estimate"]) < (hi["drift"] - lo["drift"])
    assert out["blocks"] == {"west": BLOCKS, "east": BLOCKS}
    assert out["failed_resamples"] == 0 and out["n_boot"] == 49 and out["min_pixels"] == 50
    # the drift moves west- and east-facing slopes apart: a clear contrast
    assert lo["drift"] > 0 or hi["drift"] < 0


def test_saved_model_without_curves_leaves_drift_inside_undefined(tables):
    m = tables["model"]
    empty = StackModel.build(m.bands, m.codes, m.images, np.zeros_like(m.sums), m.settings)
    assert all(m2 is None for b in empty.used.values() for m2 in b.values())
    out = topocorr.block_interval(
        {**tables, "model": empty}, blocks=_blocks(tables), n_boot=20, max_points=150
    )
    saved = out["saved_model"]
    assert saved["drift_inside"] is None
    assert np.isnan(saved["drift"]) and np.isnan(saved["drift_minus_estimate"])
    # the interval itself comes from the refits on the points, not from the saved model
    assert np.isfinite([out["low"]["drift"], out["high"]["drift"]]).all()


def test_same_seed_same_interval(tables):
    kw = {"blocks": _blocks(tables), "n_boot": 20, "max_points": 150}
    a = topocorr.block_interval(tables, seed=3, **kw)
    b = topocorr.block_interval(tables, seed=3, **kw)
    c = topocorr.block_interval(tables, seed=4, **kw)
    assert a == b
    assert a["low"] != c["low"] or a["high"] != c["high"]


def test_few_blocks_warn(tables):
    with pytest.warns(UserWarning, match="blocks in an aspect group"):
        topocorr.block_interval(tables, blocks=_blocks(tables, 4), n_boot=5, max_points=100)


def test_arguments_are_checked(tables):
    with pytest.raises(ValueError, match="unknown index"):
        topocorr.block_interval(tables, index="savi", blocks=_blocks(tables))
    with pytest.raises(ValueError, match="level"):
        topocorr.block_interval(tables, level=1.5, blocks=_blocks(tables))
    with pytest.raises(ValueError, match="one id per point"):
        topocorr.block_interval(tables, blocks=[0, 1, 2])
    with pytest.raises(ValueError, match="no point coordinates"):
        topocorr.block_interval(tables)
