"""Spatial block-bootstrap interval of the west-minus-east drift contrast (local, NumPy).

:func:`block_interval` works on the tables of :func:`topocorr.compare_export`. It measures, over
the tree points of a tile, the median trend of west-facing minus the median trend of east-facing
slopes for three quantities: the observed index trend, the drift artefact (the trend the changing
illumination alone creates, as :func:`topocorr.diagnose` computes it) and their ratio, the drift
share of the contrast.

Each resample draws spatial blocks of points with replacement, refits the stack model's c(θz)
curves from those blocks (stage 1 and stage 2, as :func:`topocorr.fit` does, from the points) and
recomputes the drift artefact with the refitted curves. The interval therefore carries the
uncertainty of c together with the spatial sampling of the points. Stage-1 sums are additive, so
the sums of each block are computed once and each resample only reruns stage 2.

The interval is around a model fitted from the compare points, not around the saved model behind a
:func:`topocorr.diagnose` map, which was fitted on a different sample; the result reports the same
contrast with the saved model beside the interval.

:func:`block_sd` uses the same block resamples to measure how much each c(θz) curve varies with the
places sampled, and stores it in the stack model for the share bracket of :func:`topocorr.diagnose`.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from . import _reference as ref
from .comparison import _arrays, _is_tree
from .stack import SUMS, StackModel

WEST: tuple[float, float] = (225.0, 315.0)
"""Aspect range (degrees) of west-facing slopes."""
EAST: tuple[float, float] = (45.0, 135.0)
"""Aspect range (degrees) of east-facing slopes."""
MIN_BLOCKS = 6
"""Fewest blocks per aspect group before :func:`block_interval` warns. On a synthetic tile the 95 %
drift interval covered the known value in 89 % of 100 samples with 4 blocks, 93 % with 6 and
95-96 % with 9 to 20 (see the compare docs); 9 or more blocks are better where the tile allows."""

MIN_SD_BLOCKS = 9
"""Fewest spatial blocks before :func:`block_sd` warns: with fewer, block resamples are often too
narrow (see :data:`MIN_BLOCKS`)."""

_M_PER_DEG = 111_320.0


def _fit_points(a: dict, model: StackModel) -> np.ndarray:
    """Points that :func:`topocorr.fit` would sample: a model stratum, slope within its classes."""
    st = a["static"]
    codes = st["stratum"].astype(int)
    edges = model.settings["slope_classes"]
    slope = np.asarray(st["slope"], float)
    ok = np.isin(codes, model.codes) & (slope >= edges[0]) & (slope <= model.settings["steep"])
    if model.settings.get("strata") == "worldcover-density" and "loss" in st:
        ok &= np.asarray(st["loss"]) == 0
    return ok


def _block_ids(static: Mapping, block_km: float) -> np.ndarray:
    """Square blocks of ``block_km`` from the points' longitude and latitude."""
    if "longitude" not in static or "latitude" not in static:
        raise ValueError(
            "the tables have no point coordinates; pass blocks= (a block id per point)"
        )
    lon, lat = np.asarray(static["longitude"], float), np.asarray(static["latitude"], float)
    x = (lon - lon.min()) * _M_PER_DEG * np.cos(np.radians(lat.mean()))
    y = (lat - lat.min()) * _M_PER_DEG
    size = block_km * 1000.0
    ix, iy = np.floor(x / size).astype(int), np.floor(y / size).astype(int)
    return ix * (iy.max() + 1) + iy


def _table_images(tables: Mapping) -> list[dict]:
    """Return the compare tables' images in the form of :attr:`StackModel.images`."""
    return [
        {"id": str(im.get("id", im["img"])), "time": im["time"], "zenith": float(im["zenith"]),
         "azimuth": float(im["azimuth"]), "sensor": im.get("sensor", "")}
        for im in tables["images"]
    ]  # fmt: skip


def _block_sums(a, fit, block, codes, bands) -> np.ndarray:
    """Stage-1 sums per block: (blocks, images, strata, bands, 6)."""
    point_codes = a["static"]["stratum"].astype(int)
    n_b = int(block.max()) + 1
    out = np.zeros((n_b, a["zen"].size, len(codes), len(bands), len(SUMS)))
    x_all = a["ci"]
    for j, code in enumerate(codes):
        sel = np.flatnonzero(fit & (point_codes == code))
        if sel.size == 0:
            continue
        onehot = np.zeros((sel.size, n_b))
        onehot[np.arange(sel.size), block[sel]] = 1.0
        x = x_all[:, sel]
        for k, band in enumerate(bands):
            y = a["data"][band][:, sel]
            ok = a["usable"][:, sel] & np.isfinite(y)
            x0, y0, w = np.where(ok, x, 0.0), np.where(ok, y, 0.0), ok.astype(float)
            terms = (w, w * x0, w * x0 * x0, w * y0, w * x0 * y0, w * y0 * y0)
            for m, term in enumerate(terms):
                out[:, :, j, k, m] = (term @ onehot).T
    return out


def _deseasonalised(years, values, ok, harmonics) -> np.ndarray:
    """Remove the harmonics per column, fitted on its usable rows only (as ref.deseasonalise)."""
    x = ref.harmonic_design(years, harmonics)
    w = ok.astype(float)
    y0 = np.where(ok, values, 0.0)
    a = np.einsum("tk,tp,tl->pkl", x, w, x)
    b = np.einsum("tk,tp->pk", x, w * y0)
    good = np.linalg.matrix_rank(a) == x.shape[1]
    beta = np.full(b.shape, np.nan)
    if good.any():
        beta[good] = np.linalg.solve(a[good], b[good][..., None])[..., 0]
    seasonal = x[:, 1:] @ beta[:, 1:].T
    return np.where(ok, values - seasonal, np.nan)


def _theil_sen(years, values, chunk: int = 256) -> np.ndarray:
    """Theil-Sen slope per column, NaN rows left out (as ref.theil_sen on the finite rows)."""
    i, j = np.triu_indices(years.size, k=1)
    dx = years[j] - years[i]
    keep = dx != 0
    i, j, dx = i[keep], j[keep], dx[keep]
    out = np.full(values.shape[1], np.nan)
    for s in range(0, values.shape[1], chunk):
        v = values[:, s : s + chunk]
        slopes = (v[j] - v[i]) / dx[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns stay NaN
            out[s : s + chunk] = np.nanmedian(slopes, axis=0)
    return out


def _trends(a, cols, series, ok, harmonics, min_obs) -> np.ndarray:
    """Theil-Sen trend of each deseasonalised column, NaN with fewer than min_obs observations."""
    years = a["years"]
    enough = ok[:, cols].sum(axis=0) >= min_obs
    out = np.full(cols.size, np.nan)
    if enough.any():
        sub = series[:, cols][:, enough]
        good = ok[:, cols][:, enough] & np.isfinite(sub)
        out[enough] = _theil_sen(years, _deseasonalised(years, sub, good, harmonics))
    return out


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    ok = np.isfinite(values) & (weights > 0)
    if not ok.any():
        return float("nan")
    v, w = values[ok], weights[ok]
    order = np.argsort(v)
    v, cw = v[order], np.cumsum(w[order])
    half = cw[-1] / 2.0
    k = int(np.searchsorted(cw, half))
    if cw[k] == half and k + 1 < v.size:  # an even total weight splits between two values
        return float((v[k] + v[k + 1]) / 2.0)
    return float(v[k])


def block_interval(
    tables: Mapping,
    *,
    index: str = "nirv",
    block_km: float = 5.0,
    blocks: Sequence[int] | np.ndarray | None = None,
    n_boot: int = 999,
    level: float = 0.95,
    min_pixels: int = 50,
    harmonics: int = 2,
    min_obs: int = 20,
    max_points: int = 1000,
    seed: int = 0,
    progress: bool = False,
) -> dict:
    """Spatial block-bootstrap interval of the west-minus-east drift contrast of a tile.

    Parameters
    ----------
    tables : dict
        From :func:`topocorr.load_tables` (the tables of :func:`topocorr.compare_export`).
    index : {"ndvi", "nbr", "ndmi", "evi", "nirv"}
        The vegetation index (NIRv or EVI for drift checks).
    block_km : float
        Side of the square spatial blocks, from the points' coordinates.
    blocks : array of int, optional
        A block id per point instead of ``block_km`` (for tables without coordinates).
    n_boot : int
        Bootstrap resamples.
    level : float
        Two-sided level of the percentile interval.
    min_pixels : int
        Fewest points of a stratum for an image to enter stage 2 in the refits (50: with a few
        hundred points per stratum, the 100 of :func:`topocorr.fit` drops too many images).
    harmonics, min_obs : int
        As in :func:`topocorr.diagnose`.
    max_points : int
        Tree points used for the trends (a seeded subsample when there are more); all fit points
        enter the refits.
    seed : int
        Seed of the subsample and the resampling.
    progress : bool
        Show a progress bar over the resamples.

    Returns
    -------
    dict
        ``estimate``, ``low`` and ``high`` for ``observed``, ``drift`` (west minus east, index
        units per year) and ``share`` (drift / observed); ``saved_model``, the same contrasts with
        the saved model's curves (the model of the tables), the drift difference to the estimate
        (``drift_minus_estimate``) and whether the saved drift lies inside the interval
        (``drift_inside``: True, False, or None when the saved model gives no drift value, for
        example when it has no curve for the tree strata; the saved contrasts are then NaN);
        ``blocks`` per aspect group, ``points`` per group, ``n_boot``, ``level``,
        ``min_pixels`` and ``block_km``.
    """
    if index not in ref.INDICES:
        raise ValueError(f"unknown index {index!r}; choose one of {', '.join(ref.INDICES)}")
    if not 0 < level < 1:
        raise ValueError("level must lie between 0 and 1")
    model: StackModel = tables["model"]
    names = list(ref.INDICES[index])
    a = _arrays(tables)
    st = a["static"]
    codes = st["stratum"].astype(int)
    fit = _fit_points(a, model)
    tree_codes = [c for c in model.codes if _is_tree(model, c)]
    tree = fit & np.isin(codes, tree_codes)
    aspect = np.asarray(st["aspect"], float) % 360
    group = np.full(codes.size, -1)
    group[tree & (aspect >= WEST[0]) & (aspect < WEST[1])] = 0
    group[tree & (aspect >= EAST[0]) & (aspect < EAST[1])] = 1
    if blocks is None:
        block_raw = _block_ids(st, block_km)
    else:
        block_raw = np.asarray(blocks).astype(int)
        if block_raw.shape != codes.shape:
            raise ValueError("blocks must give one id per point")
    _, block = np.unique(block_raw, return_inverse=True)
    n_blocks = int(block.max()) + 1

    rng = np.random.default_rng(seed)
    cols = np.flatnonzero(group >= 0)
    if cols.size > max_points:
        cols = np.sort(rng.choice(cols, max_points, replace=False))
    g, blk = group[cols], block[cols]
    blocks_per_group = {
        name: int(np.unique(blk[g == k]).size) for k, name in enumerate(("west", "east"))
    }
    if min(blocks_per_group.values()) < MIN_BLOCKS:
        warnings.warn(
            f"only {min(blocks_per_group.values())} blocks in an aspect group (fewer than "
            f"{MIN_BLOCKS}): block-bootstrap intervals from few blocks are often too narrow",
            UserWarning,
            stacklevel=2,
        )

    sums_blocks = _block_sums(a, fit, block, tree_codes, names)
    settings = {**model.settings, "min_pixels": int(min_pixels)}

    images = _table_images(tables)  # the compare tables' images: the stage-1 sums are on these

    def refit(counts: np.ndarray) -> StackModel:
        sums = np.tensordot(counts, sums_blocks, axes=(0, 0))
        return StackModel.build(names, tree_codes, images, sums, settings)

    with np.errstate(divide="ignore", invalid="ignore"):
        idx = ref.index(index, {b: a["data"][b][:, cols] for b in names})
    obs_ok = a["usable"][:, cols] & np.isfinite(idx)
    observed = _trends(a, np.arange(cols.size), idx, obs_ok, harmonics, min_obs)

    def drift(m: StackModel) -> np.ndarray:
        pred, ok = _drift_series(a, m, cols, names, index)
        return _trends(a, np.arange(cols.size), pred, ok, harmonics, min_obs)

    def contrasts(dr: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
        west, east = g == 0, g == 1
        o = _weighted_median(observed[west], weights[west]) - _weighted_median(
            observed[east], weights[east]
        )
        d = _weighted_median(dr[west], weights[west]) - _weighted_median(dr[east], weights[east])
        return o, d, (d / o if o != 0 else float("nan"))

    ones = np.ones(n_blocks)
    central = contrasts(drift(refit(ones)), np.ones(cols.size))
    saved = contrasts(drift(model), np.ones(cols.size))

    draws = np.empty((n_boot, 3))
    loop = range(n_boot)
    if progress:
        from tqdm.auto import tqdm

        loop = tqdm(loop, desc="resamples", unit="resample")
    for r in loop:
        counts = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks).astype(float)
        draws[r] = contrasts(drift(refit(counts)), counts[blk])
    q = (1 - level) / 2
    low = np.nanquantile(draws, q, axis=0)
    high = np.nanquantile(draws, 1 - q, axis=0)
    keys = ("observed", "drift", "share")
    return {
        "estimate": dict(zip(keys, central, strict=True)),
        "low": dict(zip(keys, low.tolist(), strict=True)),
        "high": dict(zip(keys, high.tolist(), strict=True)),
        "saved_model": {
            **dict(zip(keys, saved, strict=True)),
            "drift_minus_estimate": saved[1] - central[1],
            "drift_inside": (
                bool(low[1] <= saved[1] <= high[1])
                if np.isfinite([saved[1], low[1], high[1]]).all()
                else None
            ),
        },
        "blocks": blocks_per_group,
        "points": {name: int((g == k).sum()) for k, name in enumerate(("west", "east"))},
        "n_boot": int(n_boot),
        "failed_resamples": int(np.isnan(draws[:, 1]).sum()),
        "level": float(level),
        "min_pixels": int(min_pixels),
        "block_km": None if blocks is not None else float(block_km),
        "index": index,
    }


def _coef_cov(coefs: Sequence[Sequence[float]], degree: int, need: int):
    """Covariance of the resample coefficients that have the saved curve's degree, or None.

    Resamples with no curve, or a curve of another degree (a lower degree when the usable images
    span a narrow zenith range), are left out; with fewer than ``need`` left, there is none.

    Examples
    --------
    >>> _coef_cov([(1.0, 0.0), (3.0, 2.0), (0.8,)], 1, 2)
    ((2.0, 2.0), (2.0, 2.0))
    >>> _coef_cov([(1.0, 0.0), (0.8,)], 1, 2) is None
    True
    """
    kept = np.array([c for c in coefs if len(c) == degree + 1], dtype="float64")
    if kept.shape[0] < max(need, 2):
        return None
    cov = np.atleast_2d(np.cov(kept, rowvar=False, ddof=1))
    return tuple(tuple(float(v) for v in row) for row in cov)


def block_sd(
    model: StackModel,
    tables: Mapping,
    *,
    block_km: float = 5.0,
    blocks: Sequence[int] | np.ndarray | None = None,
    n_boot: int = 100,
    min_pixels: int = 50,
    min_resamples: int | None = None,
    seed: int = 0,
    progress: bool = False,
) -> StackModel:
    """Add to a stack model how much its c(θz) curves vary with the places sampled.

    The compare points (the tables of :func:`topocorr.compare_export`, the same points in every
    image) are grouped into square spatial blocks; each of ``n_boot`` resamples draws blocks with
    replacement and refits every curve from those blocks (stage 1 and stage 2, as
    :func:`topocorr.fit`). The covariance of the refitted curves' coefficients is stored per band
    and curve in :attr:`StackModel.block_cov`, in the same form as the curve's own ``cov``.
    :func:`topocorr.diagnose` then brackets the drift share with c ± 2 √(se² + sd²), where sd² is
    that covariance evaluated at the image's solar zenith as se² is from ``cov``; a variance
    computed this way is never negative. Curves without a block covariance keep
    c ± :data:`topocorr.artefact.BRACKET_SE` se. A resample that gives no curve, or a curve of
    another degree than the saved one (a lower degree when the usable images span a narrow zenith
    range), is left out of that curve's covariance; a curve with fewer than ``min_resamples``
    usable resamples gets none. Beyond the solar zenith range of the tables' images, the
    covariance extrapolates as the curve's own ``cov`` does (both are held at the saved curve's
    range).

    The spread between blocks is the variation of c between places, which does not shrink with
    more points per stratum, so the covariance is not scaled for the number of points: tables
    with fewer points per stratum than the model's sample give a covariance from fewer points,
    left as it is (``diagnose`` then rather overstates sd). ``block_sd`` warns in that case.

    Parameters
    ----------
    model : StackModel
        The saved model whose bracket is widened (usually ``tables["model"]``, or a model fitted
        with :func:`topocorr.fit` on the same collection).
    tables : dict
        From :func:`topocorr.load_tables`.
    block_km : float
        Side of the square spatial blocks, from the points' coordinates (as
        :func:`block_interval`).
    blocks : array of int, optional
        A block id per point instead of ``block_km`` (for tables without coordinates).
    n_boot : int
        Block resamples.
    min_pixels : int
        Fewest points of a stratum for an image to enter stage 2 in the refits (as
        :func:`block_interval`).
    min_resamples : int, optional
        Fewest resamples, per curve, that give a curve of the saved curve's degree; with fewer,
        the curve gets no block covariance (default: half of ``n_boot``, at least 10).
    seed : int
        Seed of the resampling.
    progress : bool
        Show a progress bar over the resamples.

    Returns
    -------
    StackModel
        A copy of ``model`` with :attr:`StackModel.block_cov` and
        :attr:`StackModel.block_info` (``block_km``, ``blocks``, ``n_boot``, ``min_pixels``,
        ``min_resamples``, ``seed``, ``points_per_stratum`` (median fit points per stratum in the
        tables), ``samples_per_stratum`` (the model's), ``scaled`` (always False), ``curves``
        (curves with a block covariance) and ``curves_without`` (curves left with the released
        bracket)).
        Saved with :meth:`StackModel.to_json`, the covariance is kept.

    Warns
    -----
    UserWarning
        Fewer than :data:`MIN_SD_BLOCKS` blocks; fewer points per stratum in the tables than the
        model's ``samples_per_stratum``; curves left without a block covariance.
    """
    if int(n_boot) < 2:
        raise ValueError("n_boot must be at least 2")
    need = int(min_resamples) if min_resamples is not None else max(10, int(n_boot) // 2)
    a = _arrays(tables)
    st = a["static"]
    codes = list(model.codes)
    point_codes = st["stratum"].astype(int)
    fit = _fit_points(a, model)
    bands = [b for b in model.bands if b in a["data"]]
    if not fit.any():
        raise ValueError(
            "the tables have no usable fit points (none in the model's strata, slope range and, "
            "for worldcover-density models, without forest loss)"
        )
    if blocks is None:
        block_raw = _block_ids(st, block_km)
    else:
        block_raw = np.asarray(blocks).astype(int)
        if block_raw.shape != point_codes.shape:
            raise ValueError("blocks must give one id per point")
    _, block = np.unique(block_raw[fit], return_inverse=True)
    full_block = np.zeros(point_codes.size, dtype=int)
    full_block[fit] = block
    n_blocks = int(block.max()) + 1 if block.size else 0
    if n_blocks < MIN_SD_BLOCKS:
        warnings.warn(
            f"only {n_blocks} spatial blocks (fewer than {MIN_SD_BLOCKS}): the block covariance "
            "of c from few blocks is often too small",
            UserWarning,
            stacklevel=2,
        )
    per_stratum = [int((fit & (point_codes == c)).sum()) for c in codes]
    points = float(np.median([n for n in per_stratum if n > 0])) if any(per_stratum) else 0.0
    samples = int(model.settings.get("samples_per_stratum", 0))
    if points < samples:
        warnings.warn(
            f"the tables have a median of {points:g} fit points per stratum, fewer than the "
            f"model's samples_per_stratum ({samples}); the block covariance is left unscaled "
            "(the variation of c between places does not shrink with more points)",
            UserWarning,
            stacklevel=2,
        )

    sums_blocks = _block_sums(a, fit, full_block, codes, bands)[:n_blocks]
    images = _table_images(tables)
    settings = {**model.settings, "min_pixels": int(min_pixels)}
    coefs: dict[str, dict[int, list]] = {b: {key: [] for key in model.curves[b]} for b in bands}
    rng = np.random.default_rng(seed)
    loop = range(int(n_boot))
    if progress:
        from tqdm.auto import tqdm

        loop = tqdm(loop, desc="block resamples", unit="resample")
    for _ in loop:
        counts = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
        sums = np.tensordot(counts.astype(float), sums_blocks, axes=(0, 0))
        refit = StackModel.build(bands, codes, images, sums, settings)
        for b in bands:
            for key, curves in coefs[b].items():
                cv = refit.curves[b].get(key)
                if cv is not None:
                    curves.append(cv.coef)

    block_cov: dict[str, dict[int, tuple]] = {}
    without = []
    for b in bands:
        block_cov[b] = {}
        for key, found in coefs[b].items():
            cov = _coef_cov(found, model.curves[b][key].degree, need)
            if cov is None:
                without.append(f"{b} {key}")
            else:
                block_cov[b][key] = cov
    if without:
        warnings.warn(
            f"{len(without)} curve(s) have fewer than {need} resamples with a curve of their "
            f"degree and keep the c ± 3.6 se bracket: {', '.join(without[:10])}"
            + (" ..." if len(without) > 10 else ""),
            UserWarning,
            stacklevel=2,
        )
    info = {
        "block_km": None if blocks is not None else float(block_km),
        "blocks": n_blocks,
        "n_boot": int(n_boot),
        "min_pixels": int(min_pixels),
        "min_resamples": need,
        "seed": int(seed),
        "points_per_stratum": points,
        "samples_per_stratum": samples,
        "scaled": False,
        "curves": sum(len(v) for v in block_cov.values()),
        "curves_without": len(without),
    }
    return dataclasses.replace(model, block_cov=block_cov, block_info=info)


def _drift_series(a, model, cols, names, index):
    """Drift series (index of F x the point's flat reflectance) and its usable mask."""
    codes = a["static"]["stratum"].astype(int)[cols]
    ci, zen = a["ci"][:, cols], a["zen"]
    ok = a["usable"][:, cols].copy()
    pred = {}
    for b in names:
        c = np.full(ci.shape, np.nan)
        for code in np.unique(codes):
            if int(code) in model.codes and model.curve(b, int(code)) is not None:
                c[:, codes == code] = np.asarray(model.c(b, int(code), zen), float)[:, None]
        f = ref.illumination_factor(ci, zen[:, None], c)
        rho = a["data"][b][:, cols]
        with np.errstate(divide="ignore", invalid="ignore"):
            good = a["usable"][:, cols] & np.isfinite(f) & (f > 0) & (rho > 0)
            ratio = np.where(good, rho / f, np.nan)
        flat = np.full(cols.size, np.nan)
        has = good.any(axis=0)
        flat[has] = np.nanmedian(ratio[:, has], axis=0)
        pred[b] = flat[None, :] * f
        ok &= np.isfinite(pred[b]) & (pred[b] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        series = ref.index(index, pred)
    return series, ok & np.isfinite(series)
