"""block_sd(): the block covariance of the c(θz) curves for the share bracket (NumPy)."""

import dataclasses
import warnings

import numpy as np
import pytest
from test_compare import N_IMAGES, N_POINTS, _tables

import topocorr
from topocorr import _reference as ref
from topocorr import interval as iv
from topocorr.artefact import BRACKET_SE, _bracket_half_width, _bracket_kind
from topocorr.comparison import BANDS, SCALE
from topocorr.stack import StackModel, load_model

N_BLOCKS = 16
ZENITHS = np.array([30.0, 40.0, 50.0, 60.0])


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fn(*args, **kwargs)


def _blocks(n=N_POINTS, k=N_BLOCKS):
    return (np.arange(n) * 7) % k


def _block_tables(sd_between, seed=0):
    """As test_compare._tables (drift 2), with c of every point moved by its block's offset."""
    rng = np.random.default_rng(seed)
    t = _tables(drift=2.0, seed=seed)
    model = t["model"]
    offset = rng.normal(0, sd_between, N_BLOCKS)
    block = _blocks()
    pts, images = t["points"], t["images"]
    zenith = np.array([im["zenith"] for im in images])
    azimuth = np.array([im["azimuth"] for im in images])
    ci = ref.cos_i(zenith[:, None], azimuth[:, None], pts["slope"][None, :], pts["aspect"][None, :])
    raw = {k: [] for k in ("pid", "img", *BANDS, "tc_flag")}
    flat = {"nir": 0.30, "red": 0.04}
    codes = pts["stratum"].astype(int)
    for i in range(N_IMAGES):
        for k in range(N_POINTS):
            if ci[i, k] <= 0.05:
                continue
            raw["pid"].append(k)
            raw["img"].append(i)
            for b in BANDS:
                if b in flat:
                    c = float(model.c(b, int(codes[k]), zenith[i])) + offset[block[k]]
                    value = flat[b] * ref.illumination_factor(ci[i, k], zenith[i], c)
                else:
                    value = 0.1
                raw[b].append(round(value * SCALE + rng.normal(0, 5)))
            raw["tc_flag"].append(0)
    t["raw"] = {k: np.asarray(v, dtype=float) for k, v in raw.items()}
    return t, offset


@pytest.fixture(scope="module")
def tables():
    return _tables(drift=2.0, seed=2)  # zenith span over 30°: refits keep degree 2


@pytest.fixture(scope="module")
def with_block(tables):
    return _quiet(topocorr.block_sd, tables["model"], tables, blocks=_blocks(), n_boot=60)


def test_block_cov_is_the_spread_of_the_refitted_curves(tables, with_block):
    """√(vᵀ block_cov v) equals the SD of the refitted curves' c inside the tables' zeniths.

    (Beyond them the refits are held at their edge values, the stored covariance follows the
    saved curve's range.)
    """
    model = tables["model"]
    a = iv._arrays(tables)
    fit = iv._fit_points(a, model)
    _, block = np.unique(_blocks()[fit], return_inverse=True)
    full = np.zeros(fit.size, dtype=int)
    full[fit] = block
    n_b = int(block.max()) + 1
    bands = list(model.bands)
    sums_b = iv._block_sums(a, fit, full, list(model.codes), bands)
    rng = np.random.default_rng(0)
    images = iv._table_images(tables)
    settings = {**model.settings, "min_pixels": 50}
    zen = np.array([im["zenith"] for im in images])
    inside = np.linspace(zen.min() + 5, zen.max() - 5, 5)  # refit ranges vary at the edges
    values = []
    for _ in range(60):
        counts = np.bincount(rng.integers(0, n_b, n_b), minlength=n_b).astype(float)
        m = StackModel.build(bands, model.codes, images, np.tensordot(counts, sums_b, 1), settings)
        values.append(m.curves["nir"][11](inside))
    sd = np.std(np.array(values), axis=0, ddof=1)
    curve = model.curves["nir"][11]
    x = (np.clip(inside, curve.zmin, curve.zmax) - curve.center) / curve.scale
    v = np.vander(x, curve.degree + 1, increasing=True)
    stored = np.sqrt(np.einsum("ij,jk,ik->i", v, np.asarray(with_block.block_cov["nir"][11]), v))
    np.testing.assert_allclose(stored, sd, rtol=1e-9)


def test_bracket_combines_curve_and_block_error(tables, with_block):
    curve = tables["model"].curves["nir"][11]
    se = curve.se(ZENITHS)
    half = _bracket_half_width(with_block, "nir", 11, ZENITHS)
    sd = np.sqrt((half / 2) ** 2 - se**2)
    assert np.all(np.isfinite(sd)) and np.all(sd > 0)
    assert np.all(half >= 2 * se)  # never narrower than the curve error alone


def test_block_sd_recovers_the_spread_between_places():
    """c offset per block, SD 0.03: the bracket's sd is near the bootstrap SD of the mean offset."""
    t, offset = _block_tables(0.03, seed=5)
    model = t["model"]
    out = _quiet(topocorr.block_sd, model, t, blocks=_blocks(), n_boot=200, seed=1)
    half = _bracket_half_width(out, "nir", 11, np.array([45.0]))[0]
    se = model.curves["nir"][11].se(45.0)
    sd = np.sqrt((half / 2) ** 2 - se**2)
    codes = t["points"]["stratum"].astype(int)
    weight = np.bincount(_blocks()[codes == 11], minlength=N_BLOCKS).astype(float)
    rng = np.random.default_rng(1)
    means = []
    for _ in range(4000):
        counts = np.bincount(rng.integers(0, N_BLOCKS, N_BLOCKS), minlength=N_BLOCKS)
        w = counts * weight
        means.append(np.sum(w * offset) / np.sum(w))
    expected = np.std(means)
    assert 0.6 < sd / expected < 1.6


def test_models_without_block_cov_keep_the_released_bracket(tables):
    model = tables["model"]
    assert model.block_cov == {} and model.block_info is None
    for code in (11, 12):
        np.testing.assert_allclose(
            _bracket_half_width(model, "nir", code, ZENITHS),
            BRACKET_SE * model.curves["nir"][code].se(ZENITHS),
            rtol=1e-12,
        )
    d = model.to_dict()
    assert "block_cov" not in d and "block_sd" not in d


def test_json_round_trip_keeps_the_block_cov(tables, with_block, tmp_path):
    path = with_block.to_json(tmp_path / "model.json")
    back = load_model(path)
    assert back.block_info == with_block.block_info
    assert back.block_cov == with_block.block_cov
    np.testing.assert_allclose(
        _bracket_half_width(back, "red", 12, ZENITHS),
        _bracket_half_width(with_block, "red", 12, ZENITHS),
    )
    assert back.id == with_block.id != tables["model"].id
    info = with_block.block_info
    assert info["scaled"] is False and info["blocks"] == N_BLOCKS and info["n_boot"] == 60


def test_curves_without_table_points_keep_the_released_bracket(tables, with_block):
    """Grass strata have no compare points: no resample curve, so no block covariance."""
    assert 21 not in with_block.block_cov["nir"]
    assert with_block.block_info["curves_without"] > 0
    model = tables["model"]
    np.testing.assert_allclose(
        _bracket_half_width(with_block, "nir", 21, ZENITHS),
        BRACKET_SE * model.curves["nir"][21].se(ZENITHS),
    )


def test_block_sd_warns(tables):
    model = tables["model"]
    with pytest.warns(UserWarning) as record:
        topocorr.block_sd(model, tables, blocks=_blocks(k=6), n_boot=20)
    text = " ".join(str(r.message) for r in record)
    assert "only 6 spatial blocks" in text
    assert "left unscaled" in text  # about 150 points per stratum, the model sampled 300
    assert "keep the c ± 3.6 se bracket" in text


def test_degree_mismatch_and_missing_curves_are_left_out():
    assert iv._coef_cov([(1.0, 0.0, 0.0)] * 5 + [(1.0, 0.0)] * 20, 2, 10) is None
    cov = iv._coef_cov([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)] * 5 + [(1.0,)] * 20, 2, 10)
    assert cov is not None and np.asarray(cov).shape == (3, 3)


def test_arguments_are_checked(tables):
    with pytest.raises(ValueError, match="n_boot"):
        topocorr.block_sd(tables["model"], tables, blocks=_blocks(), n_boot=1)
    with pytest.raises(ValueError, match="one id per point"):
        topocorr.block_sd(tables["model"], tables, blocks=[0, 1])


def test_refits_of_another_degree_give_no_block_cov():
    """Tables spanning under 30° of zenith refit at degree 1; the degree-2 curves keep 3.6 se."""
    t = _tables(seed=2)
    with pytest.warns(UserWarning) as record:
        out = topocorr.block_sd(t["model"], t, blocks=_blocks(), n_boot=20)
    assert any("keep the c ± 3.6 se bracket" in str(r.message) for r in record)
    assert 11 not in out.block_cov["nir"]
    assert out.block_info is not None and out.block_info["curves"] == 0
    assert _bracket_kind({"OLI": out}) == "se"  # no curve has a block covariance


def test_bracket_kind_needs_a_curve_with_a_block_cov(tables, with_block):
    assert _bracket_kind({"OLI": tables["model"]}) == "se"
    assert _bracket_kind({"OLI": with_block}) == "se+block"
    assert _bracket_kind({"OLI": tables["model"], "TM/ETM+": with_block}) == "se+block"


def test_no_usable_fit_points_raise(tables):
    t = dict(tables, points=dict(tables["points"], loss=np.ones(N_POINTS)))
    t["model"] = dataclasses.replace(
        tables["model"], settings={**tables["model"].settings, "strata": "worldcover-density"}
    )
    with pytest.raises(ValueError, match="no usable fit points"):
        topocorr.block_sd(t["model"], t, blocks=_blocks())
