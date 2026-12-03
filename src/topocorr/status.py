"""Bits of the ``status`` band of :func:`topocorr.diagnose`: where and why a test is unsupported.

``status`` 0 means that none of the conditions below applies. The first four bits are
**blocking**: the drift share of such a pixel cannot be assessed, and its ``risk_class`` must not
be read as low risk (:data:`BLOCKING`; ``diagnose(..., mask_unassessed=True)`` masks
``risk_class`` there). The other four are **cautions**: the share is computed, but rests on a
weaker basis.

Blocking:

* ``few_obs``: fewer usable observations than ``min_obs``;
* ``no_curve``: the pixel's stratum has no usable c curve in a band of the index (or the pixel is
  in no modelled stratum);
* ``sun_both_sides``: the sun is north of the tile in some of the model's images and south of it
  in others (near the equator), where one curve c(zenith) does not follow per-image c;
* ``no_share``: enough observations, but no defined drift share.

Cautions:

* ``fallback_curve``: a band of the index uses the curve of the stratum's land cover over all
  slope classes, because the stratum had too few usable images;
* ``zenith_outside``: more than :data:`ZENITH_OUTSIDE_LIMIT` of the series' images have a solar
  zenith outside the range the curve of the pixel's stratum was fitted on (c is held at the edge
  value there); the share counts every image, usable at the pixel or not, so it is the same for
  all pixels of a stratum;
* ``unstable_c``: the share bracket (``share_low`` to ``share_high``) spans more than one risk
  class, so the class depends on the uncertainty of c (this also catches a share made unstable by
  an observed trend near zero);
* ``forest_loss``: Hansen forest loss recorded in a year of the series (2001 onward; loss before
  2001 is not recorded).
"""

from __future__ import annotations

import numpy as np

FEW_OBS = 1
NO_CURVE = 2
SUN_BOTH_SIDES = 4
NO_SHARE = 8
FALLBACK_CURVE = 16
ZENITH_OUTSIDE = 32
UNSTABLE_C = 64
FOREST_LOSS = 128

STATUS = {
    "few_obs": FEW_OBS,
    "no_curve": NO_CURVE,
    "sun_both_sides": SUN_BOTH_SIDES,
    "no_share": NO_SHARE,
    "fallback_curve": FALLBACK_CURVE,
    "zenith_outside": ZENITH_OUTSIDE,
    "unstable_c": UNSTABLE_C,
    "forest_loss": FOREST_LOSS,
}
"""Status names and their bit values."""

BLOCKING = FEW_OBS | NO_CURVE | SUN_BOTH_SIDES | NO_SHARE
"""Bits that make a pixel not assessable."""

ZENITH_OUTSIDE_LIMIT = 0.1
"""Share of a pixel's observations outside the curve's fitted zenith range that sets
``zenith_outside``."""


def share_class(abs_share):
    """Return the risk class 1-3 of an absolute drift share (limits of ``RISK_LIMITS``)."""
    from ._reference import RISK_LIMITS

    a = np.asarray(abs_share, dtype="float64")
    return np.where(a < RISK_LIMITS[0], 1, np.where(a <= RISK_LIMITS[1], 2, 3))


def bracket_crosses_class(share_low, share_high):
    """Return True where the bracket ``share_low`` to ``share_high`` spans several risk classes.

    The class uses |share|, so a bracket that contains 0 reaches down to class 1.

    Examples
    --------
    >>> bool(bracket_crosses_class(0.25, 0.45)), bool(bracket_crosses_class(-0.1, 0.3))
    (False, True)
    """
    lo = np.asarray(share_low, dtype="float64")
    hi = np.asarray(share_high, dtype="float64")
    amax = np.maximum(np.abs(lo), np.abs(hi))
    amin = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    out = np.isfinite(lo) & np.isfinite(hi) & (share_class(amin) != share_class(amax))
    return bool(out) if out.ndim == 0 else out


def status_code(
    *,
    n_obs,
    min_obs: int,
    has_curve=True,
    sun_both_sides: bool = False,
    share=np.nan,
    observed_trend=np.nan,
    fallback=False,
    zenith_outside_share=0.0,
    share_low=np.nan,
    share_high=np.nan,
    trend_threshold: float = 0.001,
    forest_loss=False,
):
    """Return the ``status`` value(s) from the conditions of each pixel (arrays broadcast).

    ``unstable_c`` is tested only where the risk class is 1-3 (share defined, enough observations
    and |observed trend| at least ``trend_threshold``).

    Examples
    --------
    >>> int(status_code(n_obs=5, min_obs=20))
    1
    >>> decode(int(status_code(n_obs=40, min_obs=20, share=0.1, observed_trend=0.01,
    ...                        share_low=0.05, share_high=0.3, fallback=True)))
    ['fallback_curve', 'unstable_c']
    """
    n = np.asarray(n_obs, dtype="float64")
    few = ~(n >= min_obs)
    share = np.asarray(share, dtype="float64")
    obs = np.asarray(observed_trend, dtype="float64")
    no_share = ~few & ~(np.isfinite(share) & np.isfinite(obs))
    classed = ~few & ~no_share & (np.abs(obs) >= trend_threshold)
    code = (
        few * FEW_OBS
        + ~np.asarray(has_curve, dtype=bool) * NO_CURVE
        + bool(sun_both_sides) * SUN_BOTH_SIDES
        + no_share * NO_SHARE
        + np.asarray(fallback, dtype=bool) * FALLBACK_CURVE
        + (np.asarray(zenith_outside_share, dtype="float64") > ZENITH_OUTSIDE_LIMIT)
        * ZENITH_OUTSIDE
        + (classed & bracket_crosses_class(share_low, share_high)) * UNSTABLE_C
        + np.asarray(forest_loss, dtype=bool) * FOREST_LOSS
    )
    code = np.asarray(code, dtype="int64")
    return int(code) if code.ndim == 0 else code


def assessable(status) -> np.ndarray | bool:
    """Return True where no blocking bit is set.

    Examples
    --------
    >>> assessable(FALLBACK_CURVE | UNSTABLE_C), assessable(FEW_OBS | FOREST_LOSS)
    (True, False)
    """
    out = np.bitwise_and(np.asarray(status, dtype="int64"), BLOCKING) == 0
    return bool(out) if out.ndim == 0 else out


def decode(value: int) -> list[str]:
    """Names of the bits set in a ``status`` value.

    Examples
    --------
    >>> decode(SUN_BOTH_SIDES | ZENITH_OUTSIDE)
    ['sun_both_sides', 'zenith_outside']
    >>> decode(0)
    []
    """
    value = int(value)
    if value < 0 or value >= 2 ** len(STATUS):
        raise ValueError(f"not a status value: {value}")
    return [name for name, bit in STATUS.items() if value & bit]
