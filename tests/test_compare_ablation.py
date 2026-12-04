"""compare(): the ablation variants, the common mask and the block cross-validation (NumPy)."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_compare import N_POINTS, _rows, _tables
from test_stack import _simulated_model, _sums, _true_c

import topocorr
from topocorr import comparison as cmp
from topocorr.interval import _block_sums, _fit_points, _table_images
from topocorr.stack import StackModel

FROZEN = Path(__file__).parent / "data" / "compare_default_0.2.0.dev0.json"
OLD_METHODS = ["none", "cosine", "c", "scsc", "scsc-stack", "c-stack", "se-stack"]


def _blocks(n=N_POINTS, k=20):
    return (np.arange(n) * 7) % k


def _density(t):
    """Tables and a worldcover-density model: covers 10 and 11 hold the same tree data."""
    m = t["model"]
    trees = [k for k, c in enumerate(m.codes) if c in (11, 12, 13)]
    codes = [100 + c % 10 for c in (11, 12, 13)] + [110 + c % 10 for c in (11, 12, 13)]
    sums = np.concatenate([m.sums[:, trees], m.sums[:, trees]], axis=1)
    settings = {**m.settings, "strata": "worldcover-density",
                "cover_names": {"10": "trees tc<30", "11": "trees tc30-50"}}  # fmt: skip
    model = StackModel.build(m.bands, codes, m.images, sums, settings)
    old = t["points"]["stratum"].astype(int)
    alt = np.arange(old.size) % 2
    new = np.where(alt == 0, 100 + old % 10, 110 + old % 10)
    return {**t, "model": model, "points": {**t["points"], "stratum": new.astype(float)}}


# ---- default output unchanged --------------------------------------------------------------------


@pytest.mark.parametrize("drift", [0.0, 1.0])
def test_default_output_equals_the_0_2_dev_output(drift):
    """The frozen numbers are 0.2.0.dev0's output on Windows; equal there to the last bit."""
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))[f"drift{drift:g}"]
    out = topocorr.compare(_tables(drift=drift), methods=OLD_METHODS)
    if not isinstance(out, list):
        assert list(out.columns) == frozen["columns"]
    rows = _rows(out)
    assert list(rows) == OLD_METHODS
    for method, expected in frozen["rows"].items():
        got = {k: v for k, v in rows[method].items() if k != "method"}
        assert set(got) == set(expected)
        for k, v in expected.items():
            if v is None or k in ("points", "images", "tc_sun_both_sides"):
                assert got[k] == v, (method, k)
            else:  # the last bits of floating point differ between platforms' numpy builds
                assert float(got[k]) == pytest.approx(v, rel=1e-12, abs=1e-15), (method, k)


def test_default_methods_and_options_add_nothing():
    rows = _rows(topocorr.compare(_tables(), methods=["none", "scsc-stack"]))
    for r in rows.values():
        assert not {"observations", "cv_folds", "cv_uncorrected"} & set(r)
    assert cmp.DEFAULT_METHODS == ("none", "cosine", "scsc", "scsc-stack", "c-stack", "se-stack")
    assert cmp.METHODS[:7] == tuple(OLD_METHODS)


# ---- the variants --------------------------------------------------------------------------------


def test_constant_variant_has_flat_curves_equal_to_a_degree_0_model():
    m = _tables()["model"]
    const, mapping = cmp._variant_model(
        "scsc-stack-constant", m.bands, m.codes, m.images, m.sums, m.settings
    )
    assert mapping is None
    ref0 = StackModel.build(m.bands, m.codes, m.images, m.sums, {**m.settings, "degree": 0})
    grid = np.linspace(25, 60, 8)
    for b in m.bands:
        for code in (11, 12, 21):
            c = np.asarray(const.c(b, code, grid))
            assert np.ptp(c) < 1e-12
            np.testing.assert_array_equal(c, ref0.c(b, code, grid))
    rows = _rows(topocorr.compare(_tables(), methods=["scsc-stack", "scsc-stack-constant"]))
    assert rows["scsc-stack-constant"]["points"] == rows["scsc-stack"]["points"]


def test_non_robust_variant_keeps_the_weights_and_drops_only_the_biweight():
    model, zenith = _simulated_model(np.random.default_rng(3))
    kw = {"bands": model.bands, "codes": model.codes, "images": model.images}
    grid = np.linspace(zenith.min(), zenith.max(), 9)
    clean, _ = cmp._variant_model("scsc-stack-non-robust", sums=model.sums,
                                  settings=model.settings, **kw)  # fmt: skip
    assert np.abs(clean.c("nir", 11, grid) - model.c("nir", 11, grid)).max() < 0.005
    # one outlier image in trees 5-25 degrees (code 11), NIR: c far above the curve
    sums = model.sums.copy()
    rng = np.random.default_rng(9)
    x = rng.uniform(0.05, 1.0, 300)
    t0, k11 = 4, model.codes.index(11)
    sums[t0, k11, 0] = _sums(x, 0.3 * (x + _true_c(zenith[t0], base=0.12) + 0.6))
    robust = StackModel.build(model.bands, model.codes, model.images, sums, model.settings)
    plain, _ = cmp._variant_model("scsc-stack-non-robust", sums=sums, settings=model.settings, **kw)
    truth = _true_c(grid, base=0.12)
    err_robust = np.abs(robust.c("nir", 11, grid) - truth).max()
    err_plain = np.abs(plain.c("nir", 11, grid) - truth).max()
    assert err_plain > 2 * err_robust
    assert plain.settings["robust"] is False and robust.settings.get("robust", True) is True


def test_land_cover_variant_pools_density_classes_within_each_slope_class():
    t = _density(_tables())
    m = t["model"]
    pooled, mapping = cmp._variant_model(
        "scsc-stack-land-cover", m.bands, m.codes, m.images, m.sums, m.settings
    )
    assert mapping == {101: 101, 102: 102, 103: 103, 111: 101, 112: 102, 113: 103}
    assert pooled.codes == (101, 102, 103) and pooled.settings["cover_names"] == {"10": "trees"}
    by_hand = StackModel.build(m.bands, [101, 102, 103], m.images,
                               m.sums[:, :3] + m.sums[:, 3:], {**m.settings,
                               "cover_names": {"10": "trees"}})  # fmt: skip
    grid = np.linspace(25, 60, 8)
    for b in m.bands:
        for code in (101, 102):
            np.testing.assert_array_equal(pooled.c(b, code, grid), by_hand.c(b, code, grid))
    # covers 10 and 11 hold the same data here: merging them leaves the correction as it was
    rows = _rows(topocorr.compare(t, methods=["scsc-stack", "scsc-stack-land-cover"]))
    for k in ("illumination_r", "sunlit_shaded_gap", "temporal_sd_nir"):
        assert rows["scsc-stack-land-cover"][k] == pytest.approx(rows["scsc-stack"][k], abs=0.01)


def test_land_cover_variant_needs_a_density_model():
    with pytest.raises(ValueError, match="worldcover-density"):
        topocorr.compare(_tables(), methods=["scsc-stack-land-cover"])


# ---- the common mask -----------------------------------------------------------------------------


def test_common_mask_measures_every_method_on_the_same_observations():
    t = _tables(drift=1.0)
    usable = cmp._arrays(t)["usable"]  # 280-300 usable points per image, all of them forest
    methods = ["none", "c", "scsc-stack"]
    kw = {"methods": methods, "min_pixels": 285}  # per-image C fails where fewer are usable
    rows = _rows(topocorr.compare(t, common_mask=True, **kw))
    own = _rows(topocorr.compare(t, **kw))
    counts = {r["observations"] for r in rows.values()}
    assert len(counts) == 1
    per_image = usable.sum(axis=1)
    assert counts.pop() == per_image[per_image >= 285].sum() < usable.sum()
    assert rows["none"]["illumination_r"] != own["none"]["illumination_r"]
    for r in own.values():
        assert "observations" not in r


def test_an_empty_common_mask_is_an_error():
    # about 150 points per stratum: se-stack fits none with min_pixels 285
    with pytest.raises(ValueError, match=r"se-stack corrected none"):
        topocorr.compare(_tables(), methods=["none", "se-stack"], min_pixels=285, common_mask=True)


# ---- the block cross-validation ------------------------------------------------------------------


def test_folds_are_fixed_by_the_seed():
    st = {"stratum": np.zeros(N_POINTS)}
    a = cmp._folds(st, 5, 5.0, _blocks(), 0)
    assert np.array_equal(a, cmp._folds(st, 5, 5.0, _blocks(), 0))
    assert not np.array_equal(a, cmp._folds(st, 5, 5.0, _blocks(), 1))
    assert set(a) == set(range(5))
    for b in np.unique(_blocks()):  # a block stays in one fold
        assert np.unique(a[_blocks() == b]).size == 1


def test_a_point_is_corrected_by_the_other_folds_only():
    t = _tables(drift=1.0)
    a = cmp._arrays(t)
    model = t["model"]
    codes = a["static"]["stratum"].astype(int)
    tree = np.array([cmp._is_tree(model, c) for c in codes])
    fit_points = tree & (a["static"]["slope"] >= 5.0)
    inputs = [a["data"], cmp._model_series(a, model, ("nir", "red"))]
    corrected = cmp._cross_validated(t, a, model, 5, 5.0, _blocks(), 0, fit_points, inputs)
    out = corrected("scsc-stack", {})
    # fold 0 by hand: a model from the other folds' points only
    fold = cmp._folds(a["static"], 5, 5.0, _blocks(), 0)
    train, test = fold != 0, fold == 0
    tree_codes = [c for c in model.codes if cmp._is_tree(model, c)]
    sums = _block_sums(a, _fit_points(a, model) & train, np.zeros(codes.size, dtype=int),
                       tree_codes, list(model.bands))[0]  # fmt: skip
    hand = StackModel.build(model.bands, tree_codes, _table_images(t), sums,
                            {**model.settings, "min_pixels": cmp.CV_MIN_PIXELS})  # fmt: skip
    expected = cmp._correct(a, hand, "scsc-stack", fit_points, 50, inputs)
    for b in ("nir", "red"):
        np.testing.assert_allclose(out[0][b][:, test], expected[0][b][:, test], rtol=1e-12)
        np.testing.assert_allclose(out[1][b][:, test], expected[1][b][:, test], rtol=1e-12)


def test_cross_validated_rows_are_close_to_the_saved_model_rows():
    methods = ["none", "scsc", "scsc-stack", "scsc-stack-constant", "se-stack"]
    t = _tables(drift=1.0)
    cv = _rows(topocorr.compare(t, methods=methods, cv_folds=5, blocks=_blocks()))
    own = _rows(topocorr.compare(t, methods=methods))
    for m in methods:
        assert cv[m]["cv_folds"] == 5
        assert "observations" not in cv[m]
    assert cv["none"]["cv_uncorrected"] is None or np.isnan(cv["none"]["cv_uncorrected"])
    assert cv["none"]["illumination_r"] == own["none"]["illumination_r"]
    for m in ("scsc", "scsc-stack"):
        assert 0 <= cv[m]["cv_uncorrected"] < 0.05
        assert cv[m]["illumination_r"] == pytest.approx(own[m]["illumination_r"], abs=0.05)
        assert cv[m]["sunlit_shaded_gap"] == pytest.approx(own[m]["sunlit_shaded_gap"], abs=0.02)
    both = _rows(
        topocorr.compare(t, methods=methods, cv_folds=5, blocks=_blocks(), common_mask=True)
    )
    assert len({r["observations"] for r in both.values()}) == 1


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"methods": ["scsc-stack-minnaert"]}, "unknown method"),
        ({"cv_folds": 1}, "cv_folds"),
        ({"cv_folds": 5, "blocks": [0, 1, 2]}, "one id per point"),
        ({"cv_folds": 5, "blocks": np.arange(N_POINTS) % 3}, "only 3 blocks"),
        ({"cv_folds": 5}, "no point coordinates"),
    ],
)
def test_options_are_checked(kwargs, match):
    with pytest.raises(ValueError, match=match):
        topocorr.compare(_tables(), **kwargs)
