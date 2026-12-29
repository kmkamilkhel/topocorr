"""diagnose() in Earth Engine against the NumPy reference on a synthetic stack (needs Earth Engine).

Six years, six images a year, on the synthetic hill: the sun's zenith has a seasonal cycle and a
drift of -1 degree a year (as orbit drift or a sensor switch gives), and NIR has a greening trend.
Band b of image t is m_t (cos i + c_b(θz)) times the vegetation factor, so the stack model
recovers c_b and diagnose() has an exact NumPy twin.
"""

import numpy as np
import pytest
import synthetic as syn

from topocorr import _reference as ref
from topocorr import status as st
from topocorr.artefact import BRACKET_SE, OUTPUT_BANDS
from topocorr.model import HANSEN

pytestmark = pytest.mark.ee

N = 40
IN = (slice(1, -1), slice(1, -1))
T0 = 2015.0
TIMES = T0 + (np.arange(36) + 0.37) / 6.0  # six images a year
ZENITH = 45 + 12 * np.cos(2 * np.pi * TIMES) - 1.0 * (TIMES - T0)
AZIMUTH = np.full(TIMES.size, 152.0)
BRIGHTNESS = 0.8 + 0.2 * np.sin(np.arange(TIMES.size))  # image-to-image atmosphere
BASE = [0.30, 0.26, 0.06, 0.20, 0.18, 0.22]  # c per band at 45 degrees
GREENING = {"nir": 0.02}  # per year


def _c(b, zenith):
    t = (np.asarray(zenith) - 45.0) / 20.0
    return BASE[b] + 0.04 * t + 0.02 * t * t


def _hill():
    cone = syn.ee_cone(32.0, N)
    return cone.add(syn.ee_plane(10.0, 200.0, N).subtract(2000.0)).rename("elevation")


def _stack(elev):
    import ee

    from topocorr.illumination import cos_i
    from topocorr.sensors import BANDS
    from topocorr.terrain import from_elevation

    ter = from_elevation(elev)
    images = []
    for time, zen, azi, m in zip(TIMES, ZENITH, AZIMUTH, BRIGHTNESS, strict=True):
        ci = cos_i(ter, float(zen), float(azi))
        bands = []
        for b, name in enumerate(BANDS):
            veg = 1 + GREENING.get(name, 0.0) * (time - T0)
            bands.append(ci.add(float(_c(b, zen))).multiply(float(m * veg * 0.3)).rename(name))
        ms = (time - 1970) * 365.25 * 86400 * 1000
        images.append(
            ee.Image.cat(bands).set(
                {
                    "tc_sun_zenith": float(zen),
                    "tc_sun_azimuth": float(azi),
                    "tc_sensor": "L8",
                    "system:time_start": ms,
                }  # fmt: skip
            )
        )
    return ee.ImageCollection.fromImages(images)


@pytest.fixture(scope="module")
def setup():
    import topocorr

    elev = _hill()
    images = _stack(elev)
    model = topocorr.fit(
        images, dem=elev, strata=None, region=syn.ee_grid_region(N), samples_per_stratum=300,
        min_pixels=40, min_images=8, progress=False,
    )  # fmt: skip
    return elev, images, model


def test_diagnose_matches_the_reference(setup):
    import ee

    import topocorr
    from topocorr.masking import mask_bands
    from topocorr.terrain import from_elevation

    elev, images, model = setup
    out = topocorr.diagnose(images, model, dem=elev, min_obs=12)
    ter = from_elevation(elev)
    flags = ee.Image.cat(
        [
            mask_bands(ter, float(z), float(a)).select(["tc_flag"], [f"f{t}"])
            for t, (z, a) in enumerate(zip(ZENITH, AZIMUTH, strict=True))
        ]  # fmt: skip
    )
    loss_year = ee.Image(HANSEN).select(["lossyear"], ["loss_year"]).unmask(0)
    d = syn.fetch(out.addBands(ter).addBands(flags).addBands(loss_year), N, margin=1)
    slope, aspect = d["slope"][IN], d["aspect"][IN]
    first, last = int(TIMES.min()), int(TIMES.max())
    year_lost = 2000 + d["loss_year"][IN]
    forest_loss = (d["loss_year"][IN] > 0) & (year_lost >= first) & (year_lost <= last)
    code = np.where(slope < 25, 11, np.where(slope < 40, 12, 13))
    got = {k: d[k][IN] for k in OUTPUT_BANDS}
    checked = 0
    for i, j in zip(*np.nonzero(np.ones_like(slope, bool)), strict=True):
        usable = np.array([(int(d[f"f{t}"][IN][i, j]) & topocorr.flags.EXCLUDED) == 0
                           for t in range(TIMES.size)])  # fmt: skip
        if usable.sum() < 12:
            assert got["risk_class"][i, j] == 0
            assert int(got["status"][i, j]) & st.FEW_OBS
            continue
        s_ij, a_ij = np.full(TIMES.size, slope[i, j]), np.full(TIMES.size, aspect[i, j])
        ci = ref.cos_i(ZENITH, AZIMUTH, s_ij, a_ij)
        bands, c, c_low, c_high, zrange = {}, {}, {}, {}, {}
        k = int(code[i, j])
        for b, name in ((3, "nir"), (2, "red")):
            veg = 1 + GREENING.get(name, 0.0) * (TIMES - T0)
            bands[name] = (ci + _c(b, ZENITH)) * BRIGHTNESS * veg * 0.3
            c[name] = model.c(name, k, ZENITH)
            curve = model.curve(name, k)
            c_low[name] = c[name] - BRACKET_SE * curve.se(ZENITH)
            c_high[name] = c[name] + BRACKET_SE * curve.se(ZENITH)
            zrange[name] = (curve.zmin, curve.zmax)
        exp = ref.diagnose_pixel(
            TIMES, bands, ci, ZENITH, c, usable=usable, min_obs=12, c_low=c_low, c_high=c_high,
            zenith_range=zrange, fallback=any(model.used[b][k] != k for b in ("nir", "red")),
            sun_both_sides=model.sun_both_sides, forest_loss=bool(forest_loss[i, j]),
        )  # fmt: skip
        assert int(got["status"][i, j]) == exp["status"], (i, j, st.decode(exp["status"]))
        if abs(exp["observed_trend"]) > 0.001:
            assert got["share_low"][i, j] == pytest.approx(exp["share_low"], rel=0.02, abs=0.01)
            assert got["share_high"][i, j] == pytest.approx(exp["share_high"], rel=0.02, abs=0.01)
        assert got["observed_trend"][i, j] == pytest.approx(exp["observed_trend"], abs=2e-4)
        assert got["drift_trend"][i, j] == pytest.approx(exp["drift_trend"], abs=2e-4)
        assert got["illumination_trend"][i, j] == pytest.approx(exp["illumination_trend"], abs=2e-4)
        assert got["geometry_trend"][i, j] == pytest.approx(exp["geometry_trend"], abs=2e-4)
        assert got["n_obs"][i, j] == usable.sum()
        checked += 1
    assert checked > 0.8 * slope.size
    share = got["drift_share"]
    lo, hi = got["share_low"], got["share_high"]
    ok = np.isfinite(share) & (np.abs(got["observed_trend"]) > 0.001)
    assert np.all(lo[ok] <= share[ok] + 1e-6) and np.all(share[ok] <= hi[ok] + 1e-6)
    # The drift creates a real artefact on these slopes: several pixels reach medium or high risk.
    assert np.isin(got["risk_class"], (2, 3)).mean() > 0.2


def test_flat_ground_has_no_artefact(setup):
    """Validation test 2 in Earth Engine: F = 1 on flat ground, so no artefact trend."""
    import ee

    import topocorr

    _, _, model = setup
    flat = ee.Image.constant(1500.0).rename("elevation").reproject(syn.ee_projection())
    out = topocorr.diagnose(_stack(flat), model, dem=flat, min_obs=12)
    d = syn.fetch(out, 16, margin=1)
    np.testing.assert_allclose(d["drift_trend"][IN], 0.0, atol=1e-6)
    np.testing.assert_allclose(d["illumination_trend"][IN], 0.0, atol=1e-6)
    # The sun itself still drifts: on flat ground cos i = cos θz, whose trend is the geometry trend.
    cos_z = np.cos(np.radians(ZENITH))
    expected = ref.theil_sen(TIMES, ref.deseasonalise(TIMES, cos_z))
    np.testing.assert_allclose(d["geometry_trend"][IN], expected, atol=1e-5)
    assert np.isin(d["risk_class"][IN], (1, 4)).all()


def test_status_and_mask_unassessed_leave_the_0_1_bands_unchanged(setup):
    """status is added; the default mask_unassessed masks risk_class only where blocking."""
    import topocorr

    elev, images, model = setup
    # n_obs ranges from 30 to 36 on this stack: min_obs 34 leaves some pixels with too few
    out = topocorr.diagnose(images, model, dem=elev, min_obs=34, mask_unassessed=False)
    masked = topocorr.diagnose(images, model, dem=elev, min_obs=34)  # default: masked
    assert out.get("tc_mask_unassessed").getInfo() == 0
    assert masked.get("tc_mask_unassessed").getInfo() == 1
    d0, d1 = syn.fetch(out, N, margin=1), syn.fetch(masked, N, margin=1)
    status = d0["status"][IN].astype(int)
    blocking = ~st.assessable(status)
    assert blocking.any() and (~blocking).any()
    for band in OUTPUT_BANDS:
        if band != "risk_class":
            np.testing.assert_array_equal(d1[band][IN], d0[band][IN])
    risk0, risk1 = d0["risk_class"][IN], d1["risk_class"][IN]
    np.testing.assert_array_equal(risk1[~blocking], risk0[~blocking])
    valid = syn.fetch(masked.select("risk_class").mask().rename("valid"), N, margin=1)["valid"][IN]
    assert np.all(valid[blocking] == 0) and np.all(valid[~blocking] == 1)
    assert np.all(risk0[blocking] == 0)  # without sun on both sides, 0.1 already gave class 0


def test_status_false_is_the_0_1_output(setup):
    """status=False: the 0.1 bands and properties, with the values of the status=True output."""
    import topocorr

    elev, images, model = setup
    with_status = topocorr.diagnose(images, model, dem=elev, min_obs=30)
    without = topocorr.diagnose(images, model, dem=elev, min_obs=30, status=False)
    bands_0_1 = [b for b in OUTPUT_BANDS if b != "status"]
    assert without.bandNames().getInfo() == bands_0_1
    props = without.propertyNames().getInfo()
    assert "tc_mask_unassessed" not in props
    assert {"tc_index", "tc_harmonics", "tc_min_obs", "tc_sun_both_sides"} <= set(props)
    d0, d1 = syn.fetch(with_status, N, margin=1), syn.fetch(without, N, margin=1)
    for band in bands_0_1:
        np.testing.assert_array_equal(d1[band][IN], d0[band][IN])


def test_diagnose_checks_its_arguments(setup):
    import topocorr

    _, images, model = setup
    for kwargs, error, match in [
        ({"index": "savi"}, ValueError, "unknown index"),
        ({"harmonics": 4}, ValueError, "harmonics"),
        ({"min_obs": 5}, ValueError, "min_obs"),
        ({"status": False, "mask_unassessed": True}, ValueError, "status band"),
    ]:
        with pytest.raises(error, match=match):
            topocorr.diagnose(images, model, **kwargs)
    with pytest.raises(TypeError, match="StackModel"):
        topocorr.diagnose(images, object())


def test_wide_bracket_never_removes_central_observations(setup):
    """Regression: c - 2 se < 0 once masked the lower bracket and, with it, the central trends."""
    import copy
    import dataclasses

    import topocorr

    elev, images, model = setup
    wide = copy.deepcopy(model)
    for curves in wide.curves.values():
        for code, curve in curves.items():
            cov = tuple(tuple(v * 1e6 for v in row) for row in curve.cov)
            curves[code] = dataclasses.replace(curve, cov=cov)
    d0 = syn.fetch(topocorr.diagnose(images, model, dem=elev, min_obs=12), N, margin=1)
    d1 = syn.fetch(topocorr.diagnose(images, wide, dem=elev, min_obs=12), N, margin=1)
    for band in ("observed_trend", "drift_trend", "illumination_trend", "n_obs"):
        np.testing.assert_allclose(d1[band][IN], d0[band][IN], atol=1e-7, equal_nan=True)
    share, risk = d1["drift_share"][IN], d1["risk_class"][IN]
    assert np.all(risk[~np.isfinite(share)] == 0)  # no class without a defined share
    ok = np.isfinite(share)
    assert np.all(d1["share_low"][IN][ok] <= share[ok] + 1e-6)
    assert np.all(share[ok] <= d1["share_high"][IN][ok] + 1e-6)


def test_block_cov_enters_the_bracket_in_the_same_form(setup):
    """block_cov = (BRACKET_SE² / 4 - 1) cov gives 2 √(se² + sd²) = 3.6 se: the 0.2 bracket."""
    import dataclasses

    import topocorr
    from topocorr.artefact import BRACKET_SE

    elev, images, model = setup
    factor = BRACKET_SE**2 / 4 - 1
    block_cov = {
        band: {code: tuple(tuple(factor * v for v in row) for row in cv.cov)
               for code, cv in curves.items()}
        for band, curves in model.curves.items()
    }  # fmt: skip
    with_block = dataclasses.replace(model, block_cov=block_cov, block_info={"test": True})
    released = topocorr.diagnose(images, model, dem=elev, min_obs=30)
    widened = topocorr.diagnose(images, with_block, dem=elev, min_obs=30)
    assert released.get("tc_bracket").getInfo() == "se"
    assert widened.get("tc_bracket").getInfo() == "se+block"
    d0, d1 = syn.fetch(released, N, margin=1), syn.fetch(widened, N, margin=1)
    for band in ("share_low", "share_high", "drift_share", "status"):
        np.testing.assert_allclose(d1[band][IN], d0[band][IN], rtol=1e-5, atol=1e-6)
