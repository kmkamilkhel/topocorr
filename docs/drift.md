# Drift artefact and `diagnose`

## Orbit drift

Landsat 5 crossed the equator later and later between 1995 and 2007, in steps of up to about an
hour (Roy et al. 2020; Qiu et al. 2021). At the same time of year the sun then stood higher and
further towards the afternoon. West-facing slopes were lit more directly over the years and
east-facing slopes less, so uncorrected series show greening on west-facing and browning on
east-facing slopes. Landsat 7 drifted later in its mission; sensor switches (Landsat 5/7 to 8/9)
change the overpass time again.

## What `diagnose` measures

For each pixel, the stack model gives each acquisition's illumination factor per band,

F = (cos i + c) / (cos θz + c),

the reflectance of the slope relative to flat ground. `diagnose` deseasonalises the series with
annual harmonics and fits Theil-Sen trends:

| Band | Meaning |
|---|---|
| `observed_trend` | trend of the index as observed |
| `drift_trend` | **drift artefact**: the trend of F x the pixel's constant flat reflectance, the trend that the changing illumination alone creates |
| `drift_share` | drift trend / observed trend; `share_low`, `share_high` bracket it for the uncertainty of c |
| `illumination_trend` | **total illumination effect**: observed trend minus the trend of the illumination-corrected series (each band divided by F) |
| `illumination_share` | illumination trend / observed trend |
| `scaling_trend` | total minus drift: a real trend scaled by the pixel's mean illumination |
| `geometry_trend` | trend of the illumination geometry |
| `risk_class` | from the drift share: low, medium, high, no trend (observed trend below 0.001 per year), not assessable |
| `n_obs` | clear observations used |
| `status` | where and why the test is unsupported (bits below); 0 when no condition applies |

`status` separates "not assessable" from "low risk". Its first four bits are **blocking**: the
drift share cannot be assessed there. The other four are **cautions**: the share is computed but
rests on a weaker basis.

| Bit | Name | Kind | Meaning |
|---|---|---|---|
| 1 | `few_obs` | blocking | fewer usable observations than `min_obs` |
| 2 | `no_curve` | blocking | no usable c curve for a band of the index in the pixel's stratum |
| 4 | `sun_both_sides` | blocking | the sun is north of the tile in some images and south in others (near the equator) |
| 8 | `no_share` | blocking | enough observations, but no defined drift share |
| 16 | `fallback_curve` | caution | a band uses its land cover's curve over all slope classes |
| 32 | `zenith_outside` | caution | over 10 % of the series' images lie outside the fitted zenith range of the stratum's curve |
| 64 | `unstable_c` | caution | the share bracket spans more than one risk class (also when the observed trend is near zero) |
| 128 | `forest_loss` | caution | Hansen forest loss recorded in a year of the series (from 2001) |

`topocorr.status.decode(value)` names the bits; `topocorr.status.assessable(value)` is False where a
blocking bit is set. From 0.3, `diagnose` masks `risk_class` where a blocking bit is set
(`mask_unassessed`, by default on with the `status` band). `diagnose(..., mask_unassessed=False)`
keeps the 0.1 and 0.2 classes: without the sun on both sides, pixels with a blocking bit then have
risk class 0 (not assessable); with it, `diagnose` warns that the classes it keeps there are not
low risk.
`diagnose(..., status=False)` leaves the `status` band out and returns the 0.1 output, which saves
its computation on large maps.

The bracket `share_low` to `share_high` repeats the drift artefact with c moved by 3.6 standard
errors of the stage-2 curve. Curves fitted to other samples of places in the same tile can differ
by more, most at high sun (low solar zenith), so the bracket can understate the uncertainty of c;
it also leaves out how c departs locally from the tile's curve (see [Validation](validation.md)).
`unstable_c` is a caution, not a complete test. `block_sd` adds the variation of c between places,
measured from the compare points, to the bracket (see [Comparing methods](compare.md)).

The drift artefact can create or flip a trend with no vegetation change; the risk class is based on
it. The total illumination effect also contains the scaling of a real trend: on a steep shaded slope
a real greening is seen smaller than on flat ground.

## Which index

The drift artefact is strongest in NIR and NIR-based indices. NDVI cancels part of it, and in
NDVI it is often near the noise level, so an NDVI "medium" can still be a real artefact. **Use NIRv or EVI
for drift checks** (`index="nirv"`).

## Example

```python
risk = topocorr.diagnose(l5, model_l5, index="nirv")
# a series over two sensor families: one model per family
risk = topocorr.diagnose(l5.merge(oli), {"tm": model_l5, "oli": model_oli}, index="nirv")
```

A per-pixel series of more than about 200 images can run out of memory in Earth Engine; keep a map
to one sensor family or split the region. See the [Gallery](gallery.md) for maps.
