# Validation

Validated on synthetic data with known truth and on real Landsat time series at mountain forest
sites on five continents; full results in a forthcoming paper. This page summarises the tests of the
method itself and of its Earth Engine implementation. They were run with the development version.

## Does `diagnose` recover a known drift artefact?

Synthetic series with a known truth on real geometry: the sun angles, terrain and stack-model c of
the Kalam (35.5° N) and Ghandruk (28.4° N) tiles, with trends and noise added, for Landsat 5,
Landsat 5+7 and Landsat 8-9, NDVI and NIRv, with exact c and with c perturbed by its spread between
random half-samples. The stack models were fitted to one fixed set of points per tile, the same
pixels in every image. Criteria were fixed before the run. The figures below come from one random
seed of the noise, the trends and the shifts of c; with other seeds they move by up to a few
percentage points, most in the NDVI series with perturbed c. The half-sample spread is smaller than
the spread of c among refits on other samples of places (next section), so the perturbed series are
a mild test.

| Criterion | Required | Result |
|---|---|---|
| drift share within ±0.1 of the truth | ≥ 90 % of cases | 90.2-100 % in all 24 series |
| class high where the true drift share is ≥ 0.7 | ≥ 90 % | NIRv 99.6-100 %; NDVI below 90 % in 7 of the 8 Landsat 5 and 5+7 series (see below) |
| class medium or high where it is ≥ 0.5 | ≥ 95 % | 99.4-100 % |
| false high in the no-drift control | < 5 % | 0 % |

**Limit: NDVI.** Where the true drift share is at least 0.7, NDVI is classed high in only 80-90 %
of cases at Ghandruk and in 60-80 % at Kalam, where such cases are few (3-5; Landsat 5 and 5+7). These are small NDVI drift trends
near the NDVI noise level: noise inflates the observed trend, so the share comes out near 0.4 and
the class medium. All misses are classed at least medium. **Use NIRv or EVI for drift checks.**
Landsat 8-9 had no high-drift cases, so detection there is untested (share recovery 98.8-100 %).

## Is the uncertainty of c realistic?

Not fully. The `share_low`-`share_high` bracket of `diagnose` repeats the drift artefact with
c ± 3.6 standard errors of the stack curve. The 3.6 rests on refits to random halves of one fixed
set of points, used in every image, at solar zenith 30-60°: their c spread about 1.5 times the
standard error. Later checks on cached point tables, with models fitted to fixed sets of points,
found more:

- Refits on other samples of places (resampled 5 km blocks, or the two halves of a tile split into
  alternate 5 km blocks) spread c by more than the bracket allows, most at high sun (low solar
  zenith) and by different amounts at different sites.
- At 30° solar zenith and below, even the spread between random halves is well above 1.5
  standard errors.
- Where the sample pixels change from image to image, the choice of pixels enters the scatter
  between images, which the curve's standard error includes; where they repeat, it does not.
  `fit` uses one seed for all images, yet its sample pixels change from image to image: in two
  Landsat 5 images with largely the same usable pixels, the same seed picked shared pixels only as
  often as chance.

The bracket therefore understates the uncertainty of c, most at high sun, for models of `fit` as
well as for models fitted to one fixed set of points, and it leaves out how c departs locally from
the tile's curve. Read it, and
`unstable_c`, as a caution, not a complete test. From 0.3, `block_sd` adds the variation of c
between places, measured from the compare points, to the bracket (see
[Comparing methods](compare.md)).

## Earth Engine against an independent NumPy path

Four Kalam Landsat 8 scenes (solar zenith 22-63°), 2,000 pixels: topocorr in Earth Engine against
the NumPy reference (`topocorr._reference`) on Microsoft Planetary Computer data (Landsat COGs,
Copernicus GLO-30 tiles).

| Quantity | Agreement |
|---|---|
| Reflectance and clear mask | identical (≤ 3 x 10⁻⁸; mask 100 %) |
| Elevation | median 0.14 m |
| Slope / aspect | median 0.03° / 0.09° |
| cos i | 99th percentile 0.003-0.006 |
| Flags | 99.8-99.95 % |
| SCS+C with the same c and terrain | identical (≤ 3 x 10⁻⁸) |

## Known limits

- NDVI drift checks (above): use NIRv or EVI.
- The `share_low`-`share_high` bracket can understate the uncertainty of c, most at high sun, and
  leaves out local departures of c from the tile's curve (above); `block_sd` widens it by the
  variation of c between places.
- Stage 2 weights each image by the sampling variance of its own c, which is computed from the same
  fitted slope as c, so images whose c came out low weigh slightly more. The curves therefore sit
  slightly low, more so with fewer sample pixels per stratum.
- The drift artefact rests on the stack model; near the equator one c(zenith) curve cannot follow
  per-image c (`sun_both_sides`).
- `compare` reports the predicted drift left from the stack model, not a drift measured in the
  data; see [Comparing methods](compare.md).
- Sentinel-2 is not validated in 0.1, 0.2 or 0.3; its validation is planned for 0.4.

The results at the individual sites will be added here, with the paper's DOI, once the method paper
is published.
