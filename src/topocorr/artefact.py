"""Is a trend real or illumination? The artefact test.

For every pixel and acquisition the stack model gives how bright the pixel is relative to a flat
surface under the same sun, ``F_b = (cos i + c_b(θz)) / (cos θz + c_b(θz))`` per band, with c from
the pixel's stratum. All series are deseasonalised with the same harmonics, on the same
observations, and their Theil–Sen slopes (index units per year) give two illumination parts of the
observed trend (``observed_trend``):

* ``drift_trend``, the **drift artefact**: the trend that the changing illumination itself causes,
  the trend of the index of F_b times the pixel's constant flat reflectance (median of ρ / F over
  the series). It can create or flip a trend with no vegetation change (orbit drift, sensor
  switches, a changing season of the clear images);
* ``illumination_trend``, the **total illumination effect**: the observed trend minus the trend
  of the illumination-corrected series ρ / F. It also includes ``scaling_trend`` = total − drift:
  a real trend seen larger or smaller than on flat ground because of the pixel's mean
  illumination.

``drift_share`` and ``illumination_share`` divide these by the observed trend. ``risk_class`` uses
the drift share: 1 low (|share| < 0.2), 2 medium (≤ 0.5), 3 high (> 0.5), 4 no trend (|observed
trend| below ``trend_threshold``), 0 not assessable (too few observations, a band of the index
without a usable curve in the pixel's stratum, or no defined share).

``status`` says where and why the test is unsupported (bits of :mod:`topocorr.status`): four
blocking reasons (too few observations, no usable curve, sun on both sides of the tile, no defined
share), whose pixels are not assessable and must not be read as low risk, and four cautions
(land-cover fallback curve, observations outside the curve's zenith range, a bracket that spans
more than one risk class, recorded forest loss). ``risk_class`` is computed as in 0.1 and, with the
``status`` band (the default), masked where a blocking reason applies (``mask_unassessed``).

``geometry_trend`` is the Theil–Sen slope of the deseasonalised cos i. The interval ``share_low`` to
``share_high`` brackets the drift share: the drift artefact repeated with c ± :data:`BRACKET_SE`
standard errors of the stage-2 curve, spanning those two results and the central one. The bracket
is wider than ± 2 standard errors to allow for the choice of sample pixels (see
:data:`BETWEEN_SAMPLE_RATIO`); it can still understate the uncertainty of c, most at high sun.
The NumPy twin of the per-pixel computation is :func:`topocorr._reference.diagnose_pixel`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping

import ee
import numpy as np

from . import flags as _flags
from . import status as _status
from ._reference import INDICES, RISK_LIMITS
from .masking import SHADOW_SEARCH, _check_shadow_search, mask_bands
from .model import HANSEN, model_strata, strata_image
from .sensors import BANDS
from .stack import SENSOR_FAMILIES, Curve, StackModel
from .terrain import TERRAIN_SCALE, terrain

_DEG = math.pi / 180.0
_MS_PER_YEAR = 365.25 * 86400 * 1000.0
OUTPUT_BANDS = (
    "observed_trend",
    "drift_trend",
    "illumination_trend",
    "scaling_trend",
    "geometry_trend",
    "drift_share",
    "share_low",
    "share_high",
    "illumination_share",
    "risk_class",
    "n_obs",
    "status",
)
"""Bands of the image returned by :func:`diagnose`."""


BETWEEN_SAMPLE_RATIO = 1.5
"""Between-sample standard deviation of c divided by the stage-2 curve's standard error.

Refitting the stack model on 10 random halves of one fixed point set, the same pixels in every
image (Kalam and Ghandruk, Landsat 5/7 and 8-9, forest strata, solar zenith 30, 45 and 60°),
spread c by a median 1.54 standard errors (288 stratum and zenith cells). Refits on other samples
of places spread c further, most at lower solar zenith, so the value measures one kind of
resampling, not the full uncertainty of c.
"""

BRACKET_SE = 2.0 * math.sqrt(1.0 + BETWEEN_SAMPLE_RATIO**2)
"""Half-width of the share bracket in curve standard errors: 2 standard deviations of c, with the
between-sample spread added to the curve's own error, ``2 sqrt(1 + r²)``."""


def _bracket_terms(model: StackModel, band: str, code: int) -> tuple[np.ndarray, float]:
    """Covariance and multiplier of the share bracket for the curve a stratum uses.

    With a block covariance (:func:`topocorr.block_sd`): ``(cov + block_cov, 2)``, so the bracket
    is c ± 2 √(se² + sd²); otherwise ``(cov, BRACKET_SE)``, c ± 3.6 se. Both matrices are
    covariances of the curve's coefficients, so the variance they give is never negative.
    """
    curve = model.curve(band, code)
    cov = np.asarray(curve.cov, dtype="float64")
    block = model.block_cov.get(band, {}).get(model.used[band][int(code)])
    if block is None:
        return cov, BRACKET_SE
    return cov + np.asarray(block, dtype="float64"), 2.0


def _bracket_kind(models: Mapping[str, StackModel]) -> str:
    """'se+block' when at least one curve of the models has a block covariance, else 'se'."""
    has = any(cov for m in models.values() for cov in m.block_cov.values())
    return "se+block" if has else "se"


def _bracket_half_width(
    model: StackModel, band: str, code: int, zenith: float | np.ndarray
) -> float | np.ndarray:
    """Half-width of the share bracket in c at a solar zenith (NumPy, as :func:`diagnose`)."""
    curve = model.curve(band, code)
    cov, k = _bracket_terms(model, band, code)
    x = np.clip(np.asarray(zenith, dtype="float64"), curve.zmin, curve.zmax) - curve.center
    v = np.vander(np.atleast_1d(x / curve.scale), curve.degree + 1, increasing=True)
    out = k * np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", v, cov, v), 0.0))
    return float(out[0]) if np.ndim(zenith) == 0 else out


def _curve_value(
    curve: Curve, zenith: ee.Number, k: float = 0.0, cov: np.ndarray | None = None
) -> ee.Number:
    """c(θz) + k · √(vᵀ cov v), evaluated in Earth Engine (held at the fitted range's edges).

    ``cov`` defaults to the curve's own coefficient covariance (k · se(θz)).
    """
    x = zenith.max(curve.zmin).min(curve.zmax).subtract(curve.center).divide(curve.scale)
    powers = [ee.Number(1)] + [x.pow(n) for n in range(1, len(curve.coef))]
    value = ee.Number(0)
    for a, p in zip(curve.coef, powers, strict=True):
        value = value.add(p.multiply(a))
    if k:
        matrix = curve.cov if cov is None else cov
        var = ee.Number(0)
        for i, pi in enumerate(powers):
            for j, pj in enumerate(powers):
                var = var.add(pi.multiply(pj).multiply(float(matrix[i][j])))
        value = value.add(var.max(0).sqrt().multiply(k))
    return value


def _c_image(model: StackModel, band: str, stratum: ee.Image, zenith: ee.Number, side: int):
    """C of one band per pixel: the central curve (side 0) or the bracket's low or high end (∓1).

    Masked where the stratum has no usable curve, or where the central c is negative. The
    bracket values are clamped at 0 instead, so that the bracket never removes an observation
    that the central estimate uses.
    """
    codes = [code for code in model.codes if model.used[band][code] is not None]
    central = [_curve_value(model.curve(band, code), zenith) for code in codes]
    # Stratum -1 never occurs; it keeps the lists non-empty.
    c0 = stratum.remap([*codes, -1], [*central, -999]).unmask(-999)
    valid = c0.gte(0)
    if not side:
        return c0.updateMask(valid)
    shifted = []
    for code in codes:
        cov, k = _bracket_terms(model, band, code)
        shifted.append(_curve_value(model.curve(band, code), zenith, side * k, cov))
    c = stratum.remap([*codes, -1], [*shifted, 0]).unmask(0).max(0)
    return c.updateMask(valid)


def _index(name: str, b: Mapping[str, ee.Image]) -> ee.Image:
    if name == "evi":
        return (
            b["nir"]
            .subtract(b["red"])
            .multiply(2.5)
            .divide(b["nir"].add(b["red"].multiply(6)).subtract(b["blue"].multiply(7.5)).add(1))
        )
    first, second = INDICES[name][:2]
    nd = b[first].subtract(b[second]).divide(b[first].add(b[second]))
    return nd.multiply(b["nir"]) if name == "nirv" else nd


def _models_by_family(model: StackModel | Mapping[str, StackModel]) -> dict[str, StackModel]:
    if isinstance(model, StackModel):
        return {model.settings.get("sensor_family", "?"): model}
    if (
        isinstance(model, Mapping)
        and model
        and all(isinstance(m, StackModel) for m in model.values())
    ):
        return {m.settings.get("sensor_family", key): m for key, m in model.items()}
    raise TypeError("model must be a StackModel or a dict of StackModels, one per sensor family")


def diagnose(
    images: ee.ImageCollection,
    model: StackModel | Mapping[str, StackModel],
    *,
    index: str = "ndvi",
    dem: str | ee.Image = "glo30",
    harmonics: int = 2,
    min_obs: int = 20,
    trend_threshold: float = 0.001,
    shadow_search: int | None = None,
    status: bool = True,
    mask_unassessed: bool | None = None,
) -> ee.Image:
    """Map how much of each pixel's index trend comes from illumination (drift and total).

    Parameters
    ----------
    images : ee.ImageCollection
        Images from :func:`topocorr.collection` (raw reflectance).
    model : StackModel or dict of StackModel
        A stack model, or one per sensor family (Landsat 5/7, Landsat 8/9, Sentinel-2) for a
        series that spans families; each image uses its family's model.
    index : {"ndvi", "nbr", "ndmi", "evi", "nirv"}
        The vegetation index tested.
    dem : str or ee.Image
        The DEM the model was fitted with.
    harmonics : int
        Annual harmonics removed before the trends (1-3).
    min_obs : int
        Fewest usable observations of a pixel; fewer gives risk class 0.
    trend_threshold : float
        |observed trend| (index units per year) below which the risk class is 4, "no trend".
    shadow_search : int, optional
        Hill-shadow search distance in pixels; by default the model's value.
    status : bool
        Add the ``status`` band (default). With False the image is the 0.1 output: the bands of
        :data:`OUTPUT_BANDS` without ``status`` and no ``tc_mask_unassessed`` property, which saves
        the band's computation.
    mask_unassessed : bool, optional
        Mask ``risk_class`` where ``status`` has a blocking bit (:data:`topocorr.status.BLOCKING`).
        By default (None) True with ``status=True`` and False with ``status=False``; True needs
        the status band. With False, ``risk_class`` is as in 0.1 and 0.2: pixels with a blocking
        reason are not assessable even where their ``risk_class`` is 1-4 (this happens only where
        the sun is on both sides of the tile; ``diagnose`` then warns).

    Returns
    -------
    ee.Image
        Bands :data:`OUTPUT_BANDS` (without ``status`` when ``status=False``) on the 30 m grid
        of the first image; properties
        ``tc_index``, ``tc_harmonics``, ``tc_min_obs``, ``tc_mask_unassessed``, ``tc_bracket``
        (with ``status``: "se+block" when at least one curve of the models has a block
        covariance from :func:`topocorr.block_sd`, so the share bracket is c ± 2 √(se² + sd²)
        for the curves that have one; "se" when the bracket is c ± :data:`BRACKET_SE` se
        throughout) and
        ``tc_sun_both_sides`` (1 when a
        model's images have the sun north of the tile in some images and south of it in others,
        :attr:`topocorr.StackModel.sun_both_sides`; ``diagnose`` then warns, as the
        artefact estimate rests on one c(zenith) curve that does not follow per-image c there).
    """
    if index not in INDICES:
        raise ValueError(f"unknown index {index!r}; choose one of {', '.join(INDICES)}")
    if not 1 <= int(harmonics) <= 3:
        raise ValueError("harmonics must be 1, 2 or 3")
    if int(min_obs) < 2 * int(harmonics) + 3:
        raise ValueError("min_obs must exceed the number of harmonic terms by at least 2")
    mask_unassessed = _resolve_mask_unassessed(status, mask_unassessed)
    models = _models_by_family(model)
    sun_both_sides = _warn_sun_both_sides(models)
    if status:
        _warn_unassessed(sun_both_sides, mask_unassessed)
    first_model = next(iter(models.values()))
    strata = model_strata(first_model)
    edges = tuple(float(e) for e in first_model.settings["slope_classes"])
    steep = float(first_model.settings["steep"])
    search = int(shadow_search or first_model.settings.get("shadow_search", SHADOW_SEARCH))
    _check_shadow_search(search)
    needed = INDICES[index]
    harmonic_names = ["constant"] + [
        f"{f}{k}" for k in range(1, harmonics + 1) for f in ("cos", "sin")
    ]
    series = ["obs", "pred", "pred_lo", "pred_hi", "corr", "cos_i"]

    def geometry_of(image: ee.Image):
        """Terrain, masks, cos i and stratum of one image: computed once, used by every variant."""
        zenith = ee.Number(image.get("tc_sun_zenith"))
        projection = image.select(BANDS[3]).projection().atScale(TERRAIN_SCALE)
        ter = terrain(dem, projection)
        geometry = mask_bands(
            ter, zenith, ee.Number(image.get("tc_sun_azimuth")), steep=steep, shadow_search=search
        )
        ci = geometry.select("cos_i")
        usable = geometry.select("tc_flag").bitwiseAnd(_flags.EXCLUDED).eq(0)
        stratum = strata_image(strata, ter.select("slope"), edges)
        return zenith, ci, usable, stratum

    def factors(image: ee.Image, zenith, ci, stratum, side: int):
        cos_z = zenith.multiply(_DEG).cos()
        sensor = ee.String(image.get("tc_sensor"))
        out = {}
        for b in needed:
            per_family = []
            for family, m in models.items():
                members = [s for s, f in SENSOR_FAMILIES.items() if f == family] or [family]
                c = _c_image(m, b, stratum, zenith, side)
                per_family.append((ee.List(members).contains(sensor), c))
            c = ee.Image.constant(-999).updateMask(0)
            for is_family, c_family in reversed(per_family):
                c = ee.Image(ee.Algorithms.If(is_family, c_family, c))
            out[b] = ci.add(c).divide(c.add(cos_z))
        return out

    def per_image(image: ee.Image) -> ee.Image:
        image = ee.Image(image)
        zenith, ci, usable, stratum = geometry_of(image)
        f = factors(image, zenith, ci, stratum, 0)
        f_lo = factors(image, zenith, ci, stratum, -1)
        f_hi = factors(image, zenith, ci, stratum, 1)
        t = ee.Number(image.get("system:time_start")).divide(_MS_PER_YEAR).add(1970)
        terms = [ee.Image.constant(1).rename("constant")]
        for k in range(1, harmonics + 1):
            w = t.multiply(2 * math.pi * k)
            terms += [
                ee.Image.constant(w.cos()).rename(f"cos{k}"),
                ee.Image.constant(w.sin()).rename(f"sin{k}"),
            ]
        bands = {b: image.select(b) for b in needed}
        flat = []  # rho / F per band, for the central c and the bracket
        for prefix, fac in (("flat_", f), ("flatlo_", f_lo), ("flathi_", f_hi)):
            flat += [bands[b].divide(fac[b]).rename(f"{prefix}{b}") for b in needed]
        corrected = _index(index, {b: bands[b].divide(f[b]) for b in needed}).rename("corr")
        stack = ee.Image.cat(
            [
                ee.Image.constant(t).rename("t").toFloat(),
                *terms,
                _index(index, bands).rename("obs"),
                ci.rename("cos_i"),
                corrected,
                *flat,
                *[f[b].rename(f"f_{b}") for b in needed],
                *[f_lo[b].rename(f"flo_{b}") for b in needed],
                *[f_hi[b].rename(f"fhi_{b}") for b in needed],
            ]
        ).toFloat()
        valid = usable.And(stack.select("obs").mask()).And(stack.select("corr").mask())
        for b in needed:  # every band of the index needs a usable curve
            valid = valid.And(stack.select(f"f_{b}").mask()).And(stack.select(f"flat_{b}").mask())
        return stack.updateMask(valid)

    stacked = images.map(per_image)
    flat_names = [f"{p}{b}" for p in ("flat_", "flatlo_", "flathi_") for b in needed]
    flat_median = stacked.select(flat_names).median()

    def with_prediction(img: ee.Image) -> ee.Image:
        """Index of F times the pixel's constant flat reflectance: the drift artefact series."""
        img = ee.Image(img)
        pred = []
        for name, prefix, flat_prefix in (
            ("pred", "f_", "flat_"),
            ("pred_lo", "flo_", "flatlo_"),
            ("pred_hi", "fhi_", "flathi_"),
        ):
            b_pred = {
                b: img.select(f"{prefix}{b}").multiply(flat_median.select(f"{flat_prefix}{b}"))
                for b in needed
            }
            pred.append(_index(index, b_pred).rename(name))
        return img.addBands(pred)

    full = stacked.map(with_prediction)
    regression = full.select([*harmonic_names, *series]).reduce(
        ee.Reducer.linearRegression(len(harmonic_names), len(series))
    )
    coefficients = regression.select("coefficients")  # (terms x series)

    def deseasonalised(img: ee.Image) -> ee.Image:
        img = ee.Image(img)
        x = img.select(harmonic_names[1:]).toArray().toArray(1).arrayTranspose()  # 1 x (terms-1)
        seasonal = x.matrixMultiply(coefficients.arraySlice(0, 1)).arrayProject([1])
        seasonal = seasonal.arrayFlatten([series])
        values = img.select(series).subtract(seasonal)
        return ee.Image.cat([img.select("t"), values])

    ds = full.map(deseasonalised)
    # One Sen's slope per series, combined into one pass: inputs (t, series) pairs in order.
    reducer = None
    for name in series:
        one = ee.Reducer.sensSlope().setOutputs([f"trend_{name}", f"offset_{name}"])
        reducer = one if reducer is None else reducer.combine(one, None, False)
    paired = ds.map(
        lambda img: ee.Image.cat(
            [ee.Image(img).select(["t", name], [f"t_{name}", f"y_{name}"]) for name in series]
        )
    )
    trend = paired.reduce(reducer).select([f"trend_{n}" for n in series])
    n_obs = full.select("obs").count().rename("n_obs")

    obs_t = trend.select("trend_obs")
    drift_t = trend.select("trend_pred")
    total_t = obs_t.subtract(trend.select("trend_corr"))
    share = drift_t.divide(obs_t).rename("drift_share")
    lo = trend.select("trend_pred_lo").divide(obs_t)
    hi = trend.select("trend_pred_hi").divide(obs_t)
    # The bracket always contains the central value (the share need not be monotone in c).
    share_low = lo.min(hi).min(share).rename("share_low")
    share_high = lo.max(hi).max(share).rename("share_high")
    # Classes are set only where the share is defined; everything else stays 0, not assessable.
    s = share.abs().unmask(-1)
    has_trend = obs_t.abs().unmask(-1)
    risk = (
        ee.Image.constant(0)
        .where(s.gte(0).And(s.lt(RISK_LIMITS[0])), 1)
        .where(s.gte(RISK_LIMITS[0]).And(s.lte(RISK_LIMITS[1])), 2)
        .where(s.gt(RISK_LIMITS[1]), 3)
        .where(has_trend.gte(0).And(has_trend.lt(trend_threshold)), 4)
        .where(n_obs.unmask(0).lt(min_obs), 0)
        .toUint8()
        .rename("risk_class")
    )
    properties = {
        "tc_index": index,
        "tc_harmonics": harmonics,
        "tc_min_obs": min_obs,
        "tc_sun_both_sides": sun_both_sides,
    }
    extra = []
    if status:
        status_band = _status_image(
            models,
            needed,
            images,
            strata,
            edges,
            dem,
            n_obs=n_obs,
            min_obs=min_obs,
            sun_both_sides=sun_both_sides,
            share=share,
            observed=obs_t,
            share_low=share_low,
            share_high=share_high,
            risk=risk,
        )
        if mask_unassessed:
            risk = risk.updateMask(status_band.bitwiseAnd(_status.BLOCKING).eq(0))
        extra = [status_band]
        properties["tc_mask_unassessed"] = int(bool(mask_unassessed))
        properties["tc_bracket"] = _bracket_kind(models)
    return ee.Image.cat(
        [
            obs_t.rename("observed_trend"),
            drift_t.rename("drift_trend"),
            total_t.rename("illumination_trend"),
            total_t.subtract(drift_t).rename("scaling_trend"),
            trend.select("trend_cos_i").rename("geometry_trend"),
            share,
            share_low,
            share_high,
            total_t.divide(obs_t).rename("illumination_share"),
            risk,
            n_obs.toInt16(),
            *extra,
        ]
    ).set(properties)


def _status_image(
    models,
    needed,
    images,
    strata,
    edges,
    dem,
    *,
    n_obs,
    min_obs,
    sun_both_sides,
    share,
    observed,
    share_low,
    share_high,
    risk,
) -> ee.Image:
    """Return the ``status`` band (bits of :mod:`topocorr.status`), twin of ``status_code``."""
    first = ee.Image(images.first())
    projection = first.select(BANDS[3]).projection().atScale(TERRAIN_SCALE)
    stratum = strata_image(strata, terrain(dem, projection).select("slope"), edges)
    zenith_outside_share = _zenith_outside_share(models, needed, images, stratum)
    no_curve = ee.Image.constant(0)
    fallback = ee.Image.constant(0)
    for m in models.values():
        ok = [c for c in m.codes if all(m.used[b][c] is not None for b in needed)]
        fb = [c for c in ok if any(m.used[b][c] != c for b in needed)]
        no_curve = no_curve.max(stratum.remap(ok, [0] * len(ok), 1) if ok else 1)
        if fb:
            fallback = fallback.max(stratum.remap(fb, [1] * len(fb), 0))
    first_year = ee.Date(images.aggregate_min("system:time_start")).get("year")
    last_year = ee.Date(images.aggregate_max("system:time_start")).get("year")
    loss_year = ee.Image(HANSEN).select("lossyear")
    loss = (
        loss_year.gt(0)
        .And(loss_year.add(2000).gte(first_year))
        .And(loss_year.add(2000).lte(last_year))
        .unmask(0)
    )

    def class_of(a):
        return a.gte(RISK_LIMITS[0]).add(a.gt(RISK_LIMITS[1])).add(1)

    lo, hi = share_low, share_high
    amax = lo.abs().max(hi.abs())
    amin = lo.abs().min(hi.abs()).where(lo.lte(0).And(hi.gte(0)), 0)
    crosses = class_of(amin).neq(class_of(amax)).unmask(0).And(risk.gte(1).And(risk.lte(3)))
    few = n_obs.unmask(0).lt(min_obs)
    defined = share.mask().gt(0).And(observed.mask().gt(0)).unmask(0)
    bits = [
        (few, _status.FEW_OBS),
        (no_curve, _status.NO_CURVE),
        (ee.Image.constant(int(sun_both_sides)), _status.SUN_BOTH_SIDES),
        (few.Not().And(defined.Not()), _status.NO_SHARE),
        (fallback, _status.FALLBACK_CURVE),
        (zenith_outside_share.gt(_status.ZENITH_OUTSIDE_LIMIT), _status.ZENITH_OUTSIDE),
        (crosses, _status.UNSTABLE_C),
        (loss, _status.FOREST_LOSS),
    ]
    code = ee.Image.constant(0)
    for condition, bit in bits:
        code = code.add(ee.Image(condition).multiply(bit))
    return code.toUint8().rename("status")


def _zenith_outside_share(models, needed, images, stratum) -> ee.Image:
    """Return the share of the series' images outside the fitted zenith range, per stratum.

    An image counts when its solar zenith lies outside the fitted range of a band's curve of the
    pixel's stratum, in its own family's model. The zenith is a scene value (``tc_sun_zenith``),
    so the share is a property of the stratum, computed from the images' zeniths without a
    per-image band. It counts every image of the series, not only the pixel's usable
    observations.
    """
    total = images.size()
    shares: dict[int, ee.Number] = {}
    for family, m in models.items():
        members = [s for s, f in SENSOR_FAMILIES.items() if f == family] or [family]
        in_family = images.filter(ee.Filter.inList("tc_sensor", members))
        for code in m.codes:
            curves = [cv for cv in (m.curve(b, code) for b in needed) if cv is not None]
            if not curves:
                continue
            outside = ee.Filter.Or(
                *[
                    ee.Filter.Or(
                        ee.Filter.lt("tc_sun_zenith", float(cv.zmin)),
                        ee.Filter.gt("tc_sun_zenith", float(cv.zmax)),
                    )
                    for cv in curves
                ]
            )
            n = ee.Number(in_family.filter(outside).size())
            shares[code] = shares[code].add(n) if code in shares else n
    if not shares:
        return ee.Image.constant(0)
    codes = sorted(shares)
    values = ee.List([shares[c].divide(ee.Number(total).max(1)) for c in codes])
    return stratum.remap(codes, values, 0)


def _resolve_mask_unassessed(status: bool, mask_unassessed: bool | None) -> bool:
    """Return the effective ``mask_unassessed``: None follows ``status``; True needs ``status``.

    Examples
    --------
    >>> _resolve_mask_unassessed(True, None), _resolve_mask_unassessed(False, None)
    (True, False)
    """
    if mask_unassessed is None:
        return bool(status)
    if mask_unassessed and not status:
        raise ValueError("mask_unassessed needs the status band (status=True)")
    return bool(mask_unassessed)


def _warn_unassessed(sun_both_sides: int, mask_unassessed: bool) -> None:
    """Warn that classes 1-4 there are not assessable when they are kept (mask_unassessed off).

    Without the sun on both sides, every pixel with a blocking status already has risk class 0
    (not assessable), so only that case leaves classes that could be read as low risk.
    """
    if sun_both_sides and not mask_unassessed:
        warnings.warn(
            "risk_class keeps its 0.1 classes where the sun is on both sides of the tile; these "
            "pixels are not assessable (status bit sun_both_sides), not low risk. Use "
            "mask_unassessed=True (the default with status=True) to mask them.",
            UserWarning,
            stacklevel=3,
        )


def _warn_sun_both_sides(models: Mapping[str, StackModel]) -> int:
    """Warn and return 1 when any model has the sun on both sides of the tile, else 0."""
    if not any(m.sun_both_sides for m in models.values()):
        return 0
    warnings.warn(
        "the sun is north of the tile in some of the model's images and south of it in others "
        "(near the equator); the artefact estimate rests on one c(zenith) curve, which does not "
        "follow per-image c there, so read the artefact share with care (tc_sun_both_sides = 1)",
        UserWarning,
        stacklevel=3,
    )
    return 1
