# Comparing methods

Which correction works best on your stack? `compare` answers in two steps, so the Earth Engine cost
does not grow with the number of methods:

1. **`compare_export`** (Earth Engine) draws fixed sample points (`n_points` per stratum of the
   stack model, seeded) and starts two `Export.table` tasks to Google Drive: the raw table (every
   image at the points: the six reflectance bands, sun angles, `tc_flag`) and the static table
   (per point: stratum, slope, aspect, elevation, recorded forest loss, coordinates). It writes a
   manifest (JSON) and a copy of the stack model next to it.
2. **`compare`** (local, NumPy) reads the two downloaded CSV files, applies every method and
   computes the measures at the forest points. It makes no Earth Engine calls.

```python
topocorr.compare_export(oli, model, region=aoi, n_points=500, manifest="swat_compare.json")
# ... when both tasks are done, download the two CSV files next to the manifest
table = topocorr.compare("swat_compare.json")  # one row per method
```

For one 24 km Landsat 8-9 tile (269 images, 5,761 points) the export used 0.6-2.4 EECU-hours in
two runs (Earth Engine's use varies between runs of the same export) and wrote a 113 MB CSV; `compare` then took about 30 s.

## Measures

| Column | Meaning | Best |
|---|---|---|
| `illumination_r` | median over images of the correlation between NIR and cos i | 0 (negative: over-corrected) |
| `sunlit_shaded_gap` | median over images of (mean NIR, sunlit third - shaded third) / mean NIR | 0 |
| `temporal_sd_nir`, `temporal_sd_<index>` | median over points of the residual after a linear trend and annual harmonics | low |
| `out_of_range` | share of values below 0 or above 1 after correction | low |
| `predicted_drift_left` | predicted drift left (from the stack model), median over points, index units per year | 0 |
| `predicted_drift_high` | share of points whose predicted drift left reaches 0.001 per year | 0 |

**Predicted drift left (from the stack model).** Each point's illumination-only series (its
constant flat reflectance x F, the drift series of [`diagnose`](drift.md)) is passed through the
method, and the trend that remains in the deseasonalised index is taken. For `none` this is the
drift trend itself. `c-stack` leaves none wherever the model's c is usable; a band whose c is
negative (often red in forest) is left uncorrected and keeps its share of the drift. Per-image
methods leave trends of their own where their per-image c differs from image to image.

This measure **assumes that the stack model is right**: it shows what a method leaves of the drift
the model predicts, not a drift measured in the data. The data-based checks are `diagnose`
(observed trend against drift trend) and the tests summarised on the [Validation](validation.md)
page. A data-based drift sensitivity was tried and dropped: on Landsat
8-9 the sun angle barely changes between years at the same date, so the remaining sun-angle
variation is within the season, where phenology also varies and dominates.

**Bands left uncorrected where c is negative.** The stack methods (`scsc-stack`, `c-stack` and the
variants below) correct a band only where its fitted c is 0 or more: with c < 0 the factor
(cos z + c) / (cos i + c) diverges on dimly lit slopes. Elsewhere the band keeps its input value,
in `compare` as in [`correct`](illumination.md), whose `tc_flag` then sets `no_fit` and whose
`tc_corrected` leaves that band's bit unset. Per-image C and SCS+C follow the same rule image by
image. Negative c is common in the red band over forest: on the Kalam Landsat 8-9 compare tables
the red curve gave c < 0 for about 40 % of the usable forest observations (NIR about 10 %).

This matters for every index that uses red (NDVI, NIRv, EVI). Where NIR was corrected and red was
not, the index mixes a corrected and an uncorrected band; it keeps part of the illumination effect
and is not comparable with its neighbours or through time. In the output of `correct`, compute such
indices with `normalized_difference`, which flags these pixels (`<name>_mixed`), or mask them with
`tc_corrected` (both bands' bits set). In `compare`, these observations enter each method's
metrics with their mixed values, so methods that leave more of them uncorrected can look closer to
the uncorrected data; `common_mask=True` measures every method on the observations all of them
corrected. `diagnose` leaves such observations out of both its series (observed index and drift)
when the index needs the band, so they do not enter its trends.

## An example: Kalam

| method | illum. r | sunlit-shaded gap | temporal SD NIRv | predicted drift left, Landsat 5 (NIRv per year) |
|---|---|---|---|---|
| none | 0.72 | 0.66 | 0.0212 | 2.7 x 10⁻⁴ |
| cosine | -0.23 | -0.44 | 0.0347 | 1.2 x 10⁻⁴ (10 % of points ≥ 0.001) |
| C per image | 0.01 | 0.00 | 0.0298 | 6.3 x 10⁻⁵ (1.3 % ≥ 0.001) |
| SCS+C per image | 0.14 | 0.09 | 0.0284 | 7.2 x 10⁻⁵ |
| `scsc-stack` | 0.17 | 0.13 | 0.0239 | 3.0 x 10⁻⁵ |
| `c-stack` | 0.07 | 0.09 | 0.0269 | 0 |
| `se-stack` | 0.06 | 0.03 | 0.0209 | 8.3 x 10⁻⁵ |

Kalam, upper Swat (35.5° N): the first three columns from Landsat 8-9 (2013-2025), the last from
Landsat 5 (1990-2011; 172 images, 5,841 forest points). On Landsat 8-9 there is little drift to
remove: the drift trend is 7 x 10⁻⁶ per year, `scsc-stack` and `c-stack` leave about 1.5 x 10⁻⁵
(bands with c < 0 stay uncorrected), `se-stack` 7.9 x 10⁻⁵, while per-image C and SCS+C leave 1.3-1.7 x 10⁻⁴ with 0.7-2.3 % of points
at 0.001 or more, and cosine 6.7 % of points.

## Ablation variants, a common mask and block cross-validation

Three variants of `scsc-stack` take one part of the stack model away. Each is rebuilt from the
stage-1 sums stored in the model, so no Earth Engine call is needed; ask for them by name in
`methods` (they are not in the default list).

| Method | The stack model rebuilt with |
|---|---|
| `scsc-stack-constant` | one constant c per stratum (stage 2 with degree 0) |
| `scsc-stack-non-robust` | the c(θz) curve fitted without the robust (Tukey biweight) step; the inverse-variance weights are kept, as with `fit(robust=False)` |
| `scsc-stack-land-cover` | the tree-cover density classes merged into one tree cover within each slope class (their sums added); only for models fitted with `strata="worldcover-density"` |

```python
from topocorr.comparison import VARIANTS

methods = ["none", "scsc", "scsc-stack", *VARIANTS]
table = topocorr.compare("kalam_compare_oli.json", methods=methods, common_mask=True)
cv = topocorr.compare("kalam_compare_oli.json", methods=methods, cv_folds=5, block_km=5)
```

**Predicted drift left cannot rank the variants.** For a variant it is the saved model's
illumination series after the variant's correction, so it measures the variant against the saved
model's own prediction. Compare the variants by the data-based columns (illumination correlation,
sunlit-shaded gap, temporal SD), with cross-validation.

**`common_mask=True`** measures every method on the same observations: those that all the
requested methods corrected in NIR and the index bands. Each method otherwise keeps the
observations it could not correct at their input values (for example, a band whose stack c is
negative, often red in dense forest), so methods that correct fewer observations can look closer to
the uncorrected data. The column `observations` gives the number used. With a method that corrects
nothing (for example, too few points per fit), `compare` stops with an error that names it.

**Block cross-validation** (`cv_folds=5`): square blocks of `block_km` (or `blocks=`, one id per
point) are assigned to folds at random (`seed`), and each point is corrected only by fits on the
other folds' points. The stack methods and the variants are refitted from those points' stage-1
sums; per-image methods fit each image on them; every fit needs 50 points (`CV_MIN_PIXELS`). These
rows come from models fitted on the compare points, not from the saved model behind `diagnose`, so
they are not comparable with rows without cross-validation; compare cross-validated rows with each
other. `cv_uncorrected` gives the share of usable forest observations a method left uncorrected.

## An interval for the west-east drift contrast

`block_interval(tables, index="nirv")` measures, over the tile's tree points, the median trend of
west-facing minus east-facing slopes for the observed index, the drift artefact and their ratio,
and gives a percentile interval from a spatial block bootstrap. Each resample draws blocks of points
with replacement (5 km squares by default), refits the c(θz) curves from those points and recomputes
the drift artefact, so the interval carries the uncertainty of c together with the spatial sampling.
The interval belongs to a model fitted from the compare points; the result also gives the same
contrasts with the saved model (`saved_model`), which was fitted on a different sample and can
differ, mostly at low solar zenith in dense forest.

```python
tables = topocorr.load_tables("kalam_compare_l5.json")
ci = topocorr.block_interval(tables, index="nirv", block_km=5, n_boot=999)
ci["estimate"]["drift"], ci["low"]["drift"], ci["high"]["drift"], ci["blocks"]
```

`saved_model["drift_inside"]` is None when the saved model gives no drift value (for example, no
curve for the tile's tree strata); the saved contrasts are then NaN.

Block bootstraps with few blocks give intervals that are too narrow; the function warns below six
blocks per aspect group. The coverage of the 95 % intervals was measured on a synthetic Landsat
5-like tile with a known value: 100 samples of 500 points per stratum, 99 resamples each, at 4 to 20
blocks per aspect group.

| Blocks per aspect group | 4 | 6 | 9 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| Drift artefact | 0.89 | 0.93 | 0.95 | 0.96 | 0.96 | 0.96 |
| Observed trend | 0.98 | 0.99 | 0.98 | 0.98 | 0.98 | 0.98 |
| Drift share | 0.98 | 0.99 | 0.98 | 0.96 | 0.98 | 0.98 |

The drift interval falls short of 95 % at 4 blocks and is close to nominal from 9; the intervals of
the observed trend and the share are slightly conservative (0.96-0.99). Use 9 or more blocks per
aspect group where the tile allows it. In this run more blocks meant smaller blocks on the same
24 km tile (12 km squares at 4 blocks, about 5-6 km at 20); smaller blocks were not tested. With 100
samples a coverage is known to about 5 percentage points, and the result comes from one synthetic
tile; real tiles with stronger spatial clustering of c, or fewer points per stratum, may need more
blocks.

## A share bracket that includes the variation of c between places

The `share_low`-`share_high` bracket of `diagnose` repeats the drift artefact with c ± 3.6 standard
errors of the stage-2 curve. Curves refitted on other places of the same tile can differ by more
(see [Validation](validation.md)). `block_sd(model, tables)` measures that variation from the
compare points and stores it in the model:

```python
tables = topocorr.load_tables("kalam_compare_l5.json")
model = topocorr.block_sd(tables["model"], tables, block_km=5, n_boot=100)
model.to_json("kalam_l5_model_block.json")  # keeps the block covariance
out = topocorr.diagnose(images, model, index="nirv")  # tc_bracket = "se+block"
```

Each resample draws 5 km blocks of points with replacement and refits every curve, as
`block_interval` does. The covariance of the refitted curves' coefficients is stored per band and
curve (`model.block_cov`), in the same form as the curve's own coefficient covariance, and
`diagnose` brackets the drift share with c ± 2 √(se² + sd²), where sd² is that covariance evaluated
at the image's solar zenith. The variance is therefore never negative. The new bracket is usually
wider than c ± 3.6 se, but it can be narrower where c varies little between places.

- The covariance is not scaled for the number of points: the variation of c between places does
  not shrink with more points per stratum. Tables with fewer points per stratum than the model's
  sample give it from fewer points, and `block_sd` says so in a warning.
- A resample that gives no curve, or a curve of another degree than the saved one (a lower degree
  when its usable images span a narrow zenith range), is left out of that curve's covariance. A
  curve with fewer usable resamples than `min_resamples` (by default half of `n_boot`) keeps the
  c ± 3.6 se bracket, with a warning naming it.
- `block_sd` warns below 9 blocks, where block resamples are often too narrow.
- Models without a block covariance, including all models from 0.1 and 0.2, keep the c ± 3.6 se
  bracket; `tc_bracket` (with the status band) says which bracket a map used.
