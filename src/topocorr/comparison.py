"""Compare correction methods on one stack: export the raw data once, compare locally.

Two steps, so that the Earth Engine cost does not grow with the number of methods:

1. :func:`compare_export` draws fixed sample points (``n_points`` per stratum of the stack model,
   seeded) and starts two ``Export.table`` tasks: the raw table (every image sampled at the
   points: the six reflectance bands, solar zenith and azimuth, ``tc_flag``) and the static table
   (per point: stratum, slope, aspect, elevation, recorded forest loss, longitude, latitude). It
   writes a manifest (JSON: the images, the settings, the task ids) and the stack model (JSON).
2. :func:`compare` reads the downloaded tables, applies every correction method with the NumPy
   reference (:mod:`topocorr._reference`), and computes at the forest points:

   * ``illumination_r``: median over images of the correlation between NIR and cos i (0 when the
     correction removed the dependence; negative when it over-corrects);
   * ``sunlit_shaded_gap``: median over images of (mean NIR of the sunlit third − mean NIR of the
     shaded third) / mean NIR, the thirds by cos i over the whole table;
   * ``temporal_sd_nir`` and ``temporal_sd_<index>``: median over points of the root-mean-square
     residual after a linear trend and annual harmonics;
   * ``out_of_range``: share of values below 0 or above 1 after correction;
   * ``predicted_drift_left``: the predicted drift left, from the stack model. Each point's
     illumination-only series (its constant flat reflectance × the model's illumination factor
     F, the drift series of :func:`topocorr.diagnose`) is passed through the method, and the
     trend that remains in the deseasonalised index is taken (Theil-Sen, index units per year);
     the median of its absolute value over the points. For ``"none"`` this is the drift trend
     itself; ``"c-stack"`` leaves none where the model's c is usable (a band with c < 0 is left
     uncorrected);
   * ``predicted_drift_high``: share of points whose predicted drift left reaches the trend
     threshold (0.001 per year).

The predicted drift left assumes that the stack model is right: it shows what a method leaves of
the drift the model predicts, not a drift measured in the data. The data-based checks are
:func:`topocorr.diagnose` (observed trend against the drift trend) and the validation in the
documentation (Landsat 5 NIRv west-east trend difference before and after correction).

The export costs about as much as a point export of the raw stack; :func:`compare` makes no Earth
Engine calls.
"""

from __future__ import annotations

import csv
import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from . import _reference as ref
from .flags import EXCLUDED
from .sensors import BANDS
from .stack import StackModel, load_model, split_code, stratum_code

DEFAULT_METHODS = ("none", "cosine", "scsc", "scsc-stack", "c-stack", "se-stack")
"""Methods compared by default (``"none"`` is the uncorrected stack)."""
VARIANTS = ("scsc-stack-constant", "scsc-stack-non-robust", "scsc-stack-land-cover")
"""Ablation variants of ``"scsc-stack"``: the stack model rebuilt from its stored stage-1 sums
with a constant c per stratum (degree 0), without the robust (biweight) step of the curve fit
(the inverse-variance weights are kept), or with the tree-cover density classes merged into one
tree cover within each slope class (``worldcover-density`` models only)."""
METHODS = ("none", "cosine", "c", "scsc", "scsc-stack", "c-stack", "se-stack", *VARIANTS)
"""Methods :func:`compare` can apply."""
CV_MIN_PIXELS = 50
"""Fewest points per stratum (stack refits) or per image fit in the cross-validated comparison."""
_DENSITY_TREES = (11, 12, 13)
"""Cover codes of the denser tree-cover classes, merged into cover 10 by the land-cover variant."""
SCALE = 10000
"""Reflectance is exported as integers: round(ρ × SCALE)."""

_MS_PER_YEAR = 365.25 * 86400 * 1000.0
TREND_THRESHOLD = 0.001
"""|Trend| (index units per year) below which a point counts as having no trend."""


# ---- step 2: compare (NumPy) ---------------------------------------------------------------------


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return {
        k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
        for k in rows[0]
    }


def load_tables(manifest: str | Path) -> dict:
    """Read the manifest of :func:`compare_export` and the two tables downloaded next to it.

    Returns a dict with ``images`` (list of dict), ``points`` and ``raw`` (columns as arrays),
    ``model`` and ``scale``.
    """
    manifest = Path(manifest)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    here = manifest.parent
    return {
        "images": meta["images"],
        "points": _read_csv(here / meta["files"]["points"]),
        "raw": _read_csv(here / meta["files"]["raw"]),
        "model": load_model(here / meta["model"]),
        "scale": meta["settings"].get("scale", SCALE),
    }


def _arrays(tables: Mapping) -> dict:
    """Image x point arrays of reflectance (NaN where not clear), flags and cos i."""
    images, pts, raw = tables["images"], tables["points"], tables["raw"]
    order = np.argsort(pts["pid"])
    static = {k: np.asarray(v)[order] for k, v in pts.items()}
    pid = static["pid"].astype(int)
    n_t, n_p = len(images), pid.size
    raw_pid = np.asarray(raw["pid"]).astype(int)
    col = np.minimum(np.searchsorted(pid, raw_pid), n_p - 1)
    row = np.asarray(raw["img"]).astype(int)
    ok = pid[col] == raw_pid
    scale = float(tables.get("scale", SCALE))
    data = {b: np.full((n_t, n_p), np.nan) for b in BANDS}
    for b in BANDS:
        data[b][row[ok], col[ok]] = np.asarray(raw[b])[ok] / scale
    flag = np.zeros((n_t, n_p), dtype=np.int64)
    flag[row[ok], col[ok]] = np.asarray(raw["tc_flag"])[ok].astype(np.int64)
    zen = np.array([im["zenith"] for im in images], dtype=float)
    azi = np.array([im["azimuth"] for im in images], dtype=float)
    years = np.array([im["time"] for im in images], dtype=float) / _MS_PER_YEAR + 1970
    ci = ref.cos_i(zen[:, None], azi[:, None], static["slope"][None, :], static["aspect"][None, :])
    usable = np.isfinite(data["nir"]) & ((flag & EXCLUDED) == 0)
    return {"data": data, "ci": ci, "zen": zen, "years": years, "static": static, "usable": usable}


def _is_tree(model: StackModel, code: int) -> bool:
    cover, _ = split_code(int(code))
    name = str(model.settings.get("cover_names", {}).get(str(cover), cover))
    return name.startswith("trees")


def _stack_c(a: dict, model: StackModel, band: str) -> np.ndarray:
    """Return the stack model's c per image and point (NaN where no curve applies)."""
    codes = a["static"]["stratum"].astype(int)
    c = np.full((a["zen"].size, codes.size), np.nan)
    if band not in model.bands:
        return c
    for code in np.unique(codes):
        if int(code) in model.codes:
            curve = np.asarray(model.c(band, int(code), a["zen"]), dtype=float)
            c[:, codes == code] = curve[:, None]
    return c


def _correct(
    a: dict,
    model: StackModel,
    method: str,
    fit_points,
    min_pixels: int,
    inputs: Sequence[dict],
    *,
    done: dict | None = None,
    train: np.ndarray | None = None,
) -> list[dict]:
    """Each of ``inputs`` (bands on the image x point grid) after the method.

    Per-image fits (``c``, ``scsc``, ``se-stack``) come from the data ``a["data"]`` and are
    applied to every input (an input may hold only some of the bands of the first). Excluded
    or uncorrectable values keep their input value. ``done``, if given, receives per band the
    mask of the observations the method corrected (for ``"none"``: every usable observation).
    ``train``, if given, limits the ``se-stack`` fits to those points (``fit_points`` limits the
    other per-image fits).
    """
    data, ci, zen, usable = a["data"], a["ci"], a["zen"], a["usable"]
    codes = a["static"]["stratum"].astype(int)
    cos_s = np.cos(np.radians(a["static"]["slope"]))[None, :]
    cz = np.cos(np.radians(zen))[:, None]
    outs = [{b: v.copy() for b, v in x.items()} for x in inputs]
    if method == "none":
        if done is not None:
            done.update({b: usable.copy() for b in inputs[0]})
        return outs
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    for b in inputs[0]:
        y = data[b]
        pairs = [(x, out) for x, out in zip(inputs, outs, strict=True) if b in x]
        fixed = np.zeros(usable.shape, dtype=bool)
        if method == "cosine":
            fixed = usable & (ci > 0)
            for x, out in pairs:
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[b] = np.where(usable & (ci > 0), x[b] * cz / ci, x[b])
        elif method in ("c", "scsc"):
            for t in range(y.shape[0]):
                use = usable[t] & fit_points & np.isfinite(y[t])
                fit = ref.fit_c(y[t, use], ci[t, use])
                if not fit.usable(min_pixels):
                    continue
                fixed[t] = usable[t]
                top = (cz[t] if method == "c" else cos_s[0] * cz[t]) + fit.c
                for x, out in pairs:
                    out[b][t] = np.where(usable[t], x[b][t] * top / (ci[t] + fit.c), x[b][t])
        elif method in ("scsc-stack", "c-stack"):
            c = _stack_c(a, model, b)
            ok = usable & np.isfinite(c) & (c >= 0)
            fixed = ok
            top = (cos_s * cz if method == "scsc-stack" else cz) + c
            for x, out in pairs:
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[b] = np.where(ok, x[b] * top / (ci + c), x[b])
        elif method == "se-stack":
            for t in range(y.shape[0]):
                for code in np.unique(codes):
                    sel = codes == code
                    use = usable[t] & sel & np.isfinite(y[t])
                    if train is not None:
                        use &= train
                    if use.sum() < min_pixels:
                        continue
                    fit = ref.fit_c(y[t, use], ci[t, use])
                    if fit.m > 0:
                        fixed[t] |= usable[t] & sel
                        for x, out in pairs:
                            new = x[b][t] - fit.m * (ci[t] - cz[t])
                            out[b][t] = np.where(usable[t] & sel, new, out[b][t])
        else:  # the ablation variants are applied as "scsc-stack" with their own model
            raise ValueError(f"{method!r} is applied through compare()")
        if done is not None:
            done[b] = fixed
    return outs


def _variant_model(
    method: str,
    bands: Sequence[str],
    codes: Sequence[int],
    images: list[dict],
    sums: np.ndarray,
    settings: Mapping,
) -> tuple[StackModel, dict[int, int] | None]:
    """Build the stack model of ``method`` from stage-1 sums; return it and its stratum code map.

    ``"scsc-stack"`` and ``"c-stack"`` rebuild the model as it is; the variants change one
    setting (degree 0; ``robust`` False) or merge the strata of the tree-cover density classes
    (``_DENSITY_TREES``) into cover 10 within each slope class, adding their sums. The code map
    (point stratum -> model stratum) is None when the codes are unchanged.
    """
    settings = dict(settings)
    mapping = None
    if method == "scsc-stack-constant":
        settings["degree"] = 0
    elif method == "scsc-stack-non-robust":
        settings["robust"] = False
    elif method == "scsc-stack-land-cover":
        if settings.get("strata") != "worldcover-density":
            raise ValueError(
                "'scsc-stack-land-cover' merges tree-cover density classes: it needs a model "
                "fitted with strata='worldcover-density'"
            )
        mapping = {}
        for code in codes:
            cover, k = split_code(int(code))
            mapping[int(code)] = stratum_code(10, k) if cover in _DENSITY_TREES else int(code)
        merged = sorted(set(mapping.values()))
        new = np.zeros((sums.shape[0], len(merged), *sums.shape[2:]))
        for j, code in enumerate(codes):
            new[:, merged.index(mapping[int(code)])] += sums[:, j]
        names = {k: v for k, v in settings.get("cover_names", {}).items()
                 if int(k) not in _DENSITY_TREES}  # fmt: skip
        names["10"] = "trees"
        settings["cover_names"] = names
        codes, sums = merged, new
    return StackModel.build(bands, codes, images, sums, settings), mapping


def _with_codes(a: dict, mapping: dict[int, int] | None) -> dict:
    """Return ``a`` with the points' stratum codes passed through ``mapping`` (``a`` if None)."""
    if mapping is None:
        return a
    codes = a["static"]["stratum"].astype(int)
    new = np.array([mapping.get(int(c), int(c)) for c in codes], dtype=float)
    return {**a, "static": {**a["static"], "stratum": new}}


def _model_series(a: dict, model: StackModel, names: Sequence[str]) -> dict:
    """Illumination-only bands: each point's flat reflectance x F (the drift series of diagnose).

    F uses the stack model's c; the flat reflectance is the median over the point's usable
    observations of rho / F.
    """
    out = {}
    for b in names:
        f = ref.illumination_factor(a["ci"], a["zen"][:, None], _stack_c(a, model, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = a["usable"] & np.isfinite(f) & (f > 0) & (a["data"][b] > 0)
            ratio = np.where(ok, a["data"][b] / f, np.nan)
        flat = np.full(ratio.shape[1], np.nan)
        has = ok.any(axis=0)
        flat[has] = np.nanmedian(ratio[:, has], axis=0)
        out[b] = flat[None, :] * f
    return out


def _metrics(a, bands, predicted, forest, index, harmonics, min_obs) -> dict:
    ci, years = a["ci"], a["years"]
    usable = a["usable"] & forest[None, :]
    nir = np.where(usable, bands["nir"], np.nan)
    lo, hi = np.nanpercentile(np.where(usable, ci, np.nan), [100 / 3, 200 / 3])
    rs, gaps = [], []
    for t in range(nir.shape[0]):
        ok = np.isfinite(nir[t])
        if ok.sum() < 10 or np.std(ci[t, ok]) == 0 or np.std(nir[t, ok]) == 0:
            continue
        rs.append(float(np.corrcoef(ci[t, ok], nir[t, ok])[0, 1]))
        sun, shade = ok & (ci[t] >= hi), ok & (ci[t] <= lo)
        m = float(np.mean(nir[t, ok]))
        if sun.any() and shade.any() and m > 0:
            gaps.append((float(np.mean(nir[t, sun])) - float(np.mean(nir[t, shade]))) / m)
    names = ref.INDICES[index]
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = ref.index(index, {b: bands[b] for b in names})
    design = np.column_stack([ref.harmonic_design(years, harmonics), years - years.mean()])
    with np.errstate(divide="ignore", invalid="ignore"):
        pred = ref.index(index, {b: predicted[b] for b in names})
    sd_nir, sd_idx, left = [], [], []
    for k in np.flatnonzero(forest):
        ok = usable[:, k] & np.isfinite(idx[:, k])
        if ok.sum() < min_obs:
            continue
        for series, store in ((bands["nir"][:, k], sd_nir), (idx[:, k], sd_idx)):
            coef = np.linalg.lstsq(design[ok], series[ok], rcond=None)[0]
            store.append(float(np.sqrt(np.mean((series[ok] - design[ok] @ coef) ** 2))))
        use = ok & np.isfinite(pred[:, k])
        for b in names:
            use &= predicted[b][:, k] > 0
        if use.sum() < min_obs:
            continue
        trend = ref.theil_sen(years[use], ref.deseasonalise(years[use], pred[use, k], harmonics))
        if np.isfinite(trend):
            left.append(abs(float(trend)))
    values = np.concatenate([bands[b][usable] for b in BANDS])
    values = values[np.isfinite(values)]
    left = np.asarray(left, dtype=float)

    def med(v):
        return float(np.median(v)) if len(v) else None

    return {
        "illumination_r": med(rs),
        "sunlit_shaded_gap": med(gaps),
        "temporal_sd_nir": med(sd_nir),
        f"temporal_sd_{index}": med(sd_idx),
        "out_of_range": float(np.mean((values < 0) | (values > 1))) if values.size else None,
        "predicted_drift_left": med(left),
        "predicted_drift_high": float(np.mean(left >= TREND_THRESHOLD)) if left.size else None,
    }


def compare(
    tables: str | Path | Mapping,
    model: StackModel | str | Path | None = None,
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    index: str = "nirv",
    min_slope: float = 10.0,
    fit_min_slope: float = 5.0,
    min_pixels: int = 100,
    harmonics: int = 2,
    min_obs: int = 20,
    exclude_loss: bool = True,
    common_mask: bool = False,
    cv_folds: int | None = None,
    block_km: float = 5.0,
    blocks: Sequence[int] | None = None,
    seed: int = 0,
):
    """Compare correction methods on the tables of :func:`compare_export` (no Earth Engine calls).

    Parameters
    ----------
    tables : str, Path or dict
        The manifest written by :func:`compare_export` (the two CSV files downloaded next to
        it), or the dict returned by :func:`load_tables`.
    model : topocorr.StackModel, str or Path, optional
        The stack model; by default the one saved with the manifest.
    methods : sequence of str
        Any of :data:`METHODS` (``"none"`` is the uncorrected stack).
    index : {"nirv", "ndvi", "evi", "nbr", "ndmi"}
        The index for temporal noise and the drift share. NIRv by default: in NDVI the drift
        artefact is often near the noise level.
    min_slope : float
        Smallest slope (degrees) of the forest points where the metrics are measured.
    fit_min_slope, min_pixels : float, int
        Per-image fits (``"c"``, ``"scsc"``, ``"se-stack"``): smallest slope of the tree-cover
        points used, and fewest points per fit.
    harmonics : int
        Annual harmonics in the temporal-noise fit and the drift test (1-3).
    min_obs : int
        Fewest clear observations of a point.
    exclude_loss : bool
        Leave points with recorded forest loss out of the metrics.
    common_mask : bool
        Measure every method on the same observations: those that all the methods requested
        corrected (in NIR and the index bands). Adds the column ``observations``.
    cv_folds : int, optional
        Block cross-validation: square blocks of ``block_km`` (or the ``blocks`` ids, one per
        point) are assigned to ``cv_folds`` folds at random (``seed``), and each point is
        corrected by fits on the other folds' points only. Stack methods and the variants are
        refitted from those points' stage-1 sums; per-image methods fit each image on them;
        every fit needs :data:`CV_MIN_PIXELS` (50) points. These rows come from models fitted on
        the compare points, not from the saved model, so they are not comparable with rows
        without cross-validation. Adds ``cv_folds`` and ``cv_uncorrected`` (share of the usable
        forest observations a method left uncorrected; None for ``"none"``).
    block_km, blocks, seed
        Blocks and seed of the cross-validation (unused without ``cv_folds``).

    Returns
    -------
    list of dict, or pandas.DataFrame when pandas is installed
        One row per method: ``method``, ``points``, ``images``, ``illumination_r``,
        ``sunlit_shaded_gap``, ``temporal_sd_nir``, ``temporal_sd_<index>``,
        ``out_of_range``, ``predicted_drift_left``, ``predicted_drift_high`` (the predicted
        drift left assumes that the stack model is right; see the module documentation) and
        ``tc_sun_both_sides``: 1 when the model's images have the sun north of the tile in
        some images and south of it in others (near the equator;
        :attr:`topocorr.StackModel.sun_both_sides`), else 0. ``compare`` then warns: it
        applies every method as named, while :func:`topocorr.correct` would use per-image
        SCS+C instead of ``"scsc-stack"`` and per-image C instead of ``"c-stack"``.
        Columns added by the options: ``observations`` (``common_mask``), ``cv_folds`` and
        ``cv_uncorrected`` (``cv_folds``).

        For the variants (:data:`VARIANTS`) ``predicted_drift_left`` is the saved model's
        illumination series after the variant's correction: it measures each variant against
        the saved model's prediction and cannot rank the variants. Compare them by the data-based
        columns, with ``cv_folds``.

    Examples
    --------
    ``table = topocorr.compare("topocorr_compare.json")``
    """
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown method {m!r}; choose from {', '.join(METHODS)}")
    if index not in ref.INDICES:
        raise ValueError(f"unknown index {index!r}; choose one of {', '.join(ref.INDICES)}")
    if not 1 <= int(harmonics) <= 3:
        raise ValueError("harmonics must be 1, 2 or 3")
    t = load_tables(tables) if isinstance(tables, (str, Path)) else dict(tables)
    if model is not None:
        t["model"] = load_model(model) if isinstance(model, (str, Path)) else model
    model = t.get("model")
    if not isinstance(model, StackModel):
        raise TypeError("a stack model is needed: pass model= or a manifest from compare_export")
    if cv_folds is not None and int(cv_folds) < 2:
        raise ValueError("cv_folds must be 2 or more (or None: no cross-validation)")
    if "scsc-stack-land-cover" in methods and model.settings.get("strata") != "worldcover-density":
        raise ValueError(
            "'scsc-stack-land-cover' merges tree-cover density classes: it needs a model fitted "
            "with strata='worldcover-density'"
        )
    sun_both_sides = _warn_sun_both_sides(model)
    a = _arrays(t)
    codes = a["static"]["stratum"].astype(int)
    tree = np.array([_is_tree(model, c) for c in codes])
    slope = a["static"]["slope"]
    forest = tree & (slope >= min_slope)
    if exclude_loss and "loss" in a["static"]:
        forest &= a["static"]["loss"] == 0
    fit_points = tree & (slope >= fit_min_slope)
    series = _model_series(a, model, ref.INDICES[index])
    inputs = [a["data"], series]
    need = list(dict.fromkeys(["nir", *ref.INDICES[index]]))

    saved = {  # the variants rebuilt from the saved model's stored sums
        m: _variant_model(m, model.bands, model.codes, model.images, model.sums, model.settings)
        for m in methods
        if m in VARIANTS
    }

    def plain(method: str, done: dict | None) -> list[dict]:
        if method in VARIANTS:
            m_model, mapping = saved[method]
            return _correct(_with_codes(a, mapping), m_model, "scsc-stack", fit_points,
                            int(min_pixels), inputs, done=done)  # fmt: skip
        return _correct(a, model, method, fit_points, int(min_pixels), inputs, done=done)

    corrected = plain
    if cv_folds is not None:
        corrected = _cross_validated(
            t, a, model, int(cv_folds), block_km, blocks, seed, fit_points, inputs
        )

    def mask(done: dict) -> np.ndarray:
        return np.logical_and.reduce([done[b] for b in need])

    common = None
    if common_mask:
        common = a["usable"].copy()
        empty = []
        for method in methods:
            done: dict = {}
            corrected(method, done)
            own = mask(done)
            if not (own & forest[None, :]).any():
                empty.append(method)
            common &= own
        if not (common & forest[None, :]).any():
            raise ValueError(
                "common_mask: no forest observation was corrected by every method"
                + (f" ({', '.join(empty)} corrected none)" if empty else "")
                + "; leave such methods out or lower min_pixels"
            )
    rows = []
    for method in methods:
        done = {}
        bands, predicted = corrected(method, done)
        row = {"method": method, "points": int(forest.sum()), "images": int(a["zen"].size)}
        row["tc_sun_both_sides"] = sun_both_sides
        on = a if common is None else {**a, "usable": common}
        row.update(_metrics(on, bands, predicted, forest, index, int(harmonics), int(min_obs)))
        if common is not None:
            row["observations"] = int((common & forest[None, :]).sum())
        if cv_folds is not None:
            usable = a["usable"] & forest[None, :]
            left = usable & ~mask(done)
            row["cv_folds"] = int(cv_folds)
            row["cv_uncorrected"] = (
                None if method == "none" else float(left.sum() / max(int(usable.sum()), 1))
            )
        rows.append(row)
    try:
        import pandas as pd
    except ImportError:
        return rows
    return pd.DataFrame(rows).set_index("method")


def _folds(static: Mapping, k: int, block_km: float, blocks, seed: int) -> np.ndarray:
    """Fold of each point: square blocks (or ``blocks`` ids) assigned to ``k`` folds at random."""
    from .interval import _block_ids

    if blocks is None:
        raw = _block_ids(static, block_km)
    else:
        raw = np.asarray(blocks).astype(int)
        if raw.shape != np.asarray(static["stratum"]).shape:
            raise ValueError("blocks must give one id per point")
    _, block = np.unique(raw, return_inverse=True)
    n = int(block.max()) + 1
    if n < k:
        raise ValueError(f"only {n} blocks for {k} folds: use smaller blocks or fewer folds")
    fold_of = np.random.default_rng(seed).permutation(np.arange(n) % k)
    return fold_of[block]


def _cross_validated(t, a, model, k, block_km, blocks, seed, fit_points, inputs):
    """``corrected(method, done)`` where each point's correction comes from the other folds.

    Stack methods and their variants are refitted from the stage-1 sums of the other folds'
    points (tree strata, ``min_pixels`` :data:`CV_MIN_PIXELS`); per-image methods fit each image
    on the other folds' points. The predicted series (``inputs[1]``) stays the saved model's.
    """
    from .interval import _block_sums, _fit_points, _table_images

    fold = _folds(a["static"], k, block_km, blocks, seed)
    tree_codes = [c for c in model.codes if _is_tree(model, c)]
    names = [b for b in model.bands if b in a["data"]]
    sums = _block_sums(a, _fit_points(a, model), fold, tree_codes, names)
    total = sums.sum(axis=0)
    images = _table_images(t)
    settings = {**model.settings, "min_pixels": CV_MIN_PIXELS}

    def corrected(method: str, done: dict) -> list[dict]:
        if method in ("none", "cosine"):  # nothing fitted
            return _correct(a, model, method, fit_points, CV_MIN_PIXELS, inputs, done=done)
        outs = [{b: np.full(x[b].shape, np.nan) for b in x} for x in inputs]
        for f in range(k):
            train, test = fold != f, fold == f
            part: dict = {}
            if method in ("scsc-stack", "c-stack", *VARIANTS):
                m_f, mapping = _variant_model(
                    method, names, tree_codes, images, total - sums[f], settings
                )
                base = "c-stack" if method == "c-stack" else "scsc-stack"
                res = _correct(_with_codes(a, mapping), m_f, base, fit_points, CV_MIN_PIXELS,
                               inputs, done=part)  # fmt: skip
            else:
                res = _correct(a, model, method, fit_points & train, CV_MIN_PIXELS, inputs,
                               done=part, train=train)  # fmt: skip
            for out, r in zip(outs, res, strict=True):
                for b in out:
                    out[b][:, test] = r[b][:, test]
            for b, m in part.items():
                done.setdefault(b, np.zeros(m.shape, dtype=bool))[:, test] = m[:, test]
        return outs

    return corrected


def _warn_sun_both_sides(model: StackModel) -> int:
    """Warn and return 1 when the model has the sun on both sides of the tile, else 0."""
    if not model.sun_both_sides:
        return 0
    warnings.warn(
        "the sun is north of the tile in some of the model's images and south of it in others "
        "(near the equator); one c(zenith) curve cannot follow per-image c there. compare applies "
        "every method as named, while correct() would use per-image SCS+C instead of 'scsc-stack' "
        "and per-image C instead of 'c-stack'; read the stack methods' rows and the predicted "
        "drift left with care (tc_sun_both_sides = 1)",
        UserWarning,
        stacklevel=3,
    )
    return 1
