# Decisions

Every judgment call in `drc`, the alternatives, and why. Numbers quoted as evidence come from
runs on the real GDSC2 data; the script that produced the stage-2 table is noted where it is used.

Conventions that bind the whole project are in [Units and conventions](#units-and-conventions).
Read that first: most later choices follow from it.

---

## Units and conventions

### Dose is log10 µM everywhere, converted once in `io.py`

Fitting happens in log dose because the Hill curve is a sigmoid in log dose, not in dose: the
errors on log EC50 are close to symmetric and the optimiser is far better behaved. The choice is
then which log.

- **Chosen:** log10 µM, fixed on day 1, in every module, every column name and every plot axis.
- **Alternative:** natural log, which is what GDSC publishes (`LN_IC50`).
- **Why:** log10 is what people read off a plot — one unit is one ten-fold dilution, and the GDSC
  dose series is a 3.16-fold (half-log) dilution, so doses land on neat half-integers. Natural log
  would match GDSC's file but nothing else.
- **Where the conversion lives:** `io.load_published()` divides `LN_IC50` by `ln 10` and names the
  column `gdsc_log10_ic50`. That function is the only place in the package that knows GDSC's units,
  so there is exactly one boundary to get right. Anything that leaves `io.py` is already log10 µM.

Mixing log bases is the classic silent error in this analysis: a factor of 2.303 on every IC50 is
large enough to be wrong and small enough to look plausible.

### Parameter order is always `(top, bottom, log_ec50, h)`

Fixed in `models.py` and used identically by `fit.py`, the bounds arrays and every `Fit.params`.
Positional parameter vectors are easy to permute by accident; one order everywhere means a
mismatch shows up immediately rather than as a subtly wrong curve.

### Viability, not percent

Normalisation puts DMSO at 1 and blank at 0, and nothing is rescaled to 0–100. The 4PL bounds,
the RMSE cutoff and GDSC's own published AUC are all on this scale.

---

## Stage 1: data

### GDSC2 release 8.5, with the raw well intensities

- **Chosen:** GDSC2 8.5 (October 2023), both the public raw well file and Sanger's fitted file.
- **Why:** it is the only large public screen that ships raw well intensities *and* the screen
  owner's own fitted IC50s. Fitting the raw data and comparing against the published fits is the
  whole validation argument of this project; a dataset with only summary values could not support it.

### Which `DRUG_ID` per compound

Every compound is identified by its `DRUG_ID` in the GDSC2 raw and fitted files.

| Compound | GDSC2 `DRUG_ID` | Cell lines (raw data) |
| --- | --- | --- |
| Dabrafenib | 1373 | 958 |
| Lapatinib | 1558 | 966 |
| Cisplatin | 1005 | 760 |
| Nutlin-3a | 1047 (listed as "Nutlin-3a (-)") | 968 |
| Docetaxel | 1007 | 967 |
| Docetaxel (1819) | 1819 | 717 |

GDSC2 screened docetaxel twice, so it has two rows: five drugs, six sets of curves.

- **Chosen:** keep both screens, fitted and reported separately. 1007 stays the main docetaxel
  screen, under the name `Docetaxel`; the second is named `Docetaxel (1819)`.
- **Why 1007 is the main one:** it covers more cell lines (967 vs 717) with more wells per line
  (median 28 vs 7). Sanger published fits for 670 of the 717 lines in 1819, so only those can be
  validated in stage 4.
- **Why never pooled:** the dose ranges barely overlap (1.2e-5–0.0125 µM vs 0.003–3 µM) and the two
  screens share no plates.
- **What the second screen adds:** 716 cell lines are in both, so the two can be compared line by
  line. They are the same drug, so they must not be counted as two drugs in the stage-5 tests.
- **Amended in stage 3:** 1819 is fitted and kept in `fits.parquet`, but it is left out of the
  headline figures and the drug-level summaries. `io.main_screens()` is the one filter that does
  this, and `results/figures/supp_docetaxel_screens.png` is the evidence for it. Keeping the rows
  and reporting them are separate decisions; only the second one changed.

Note the dose scale: the main docetaxel screen tops out near 10 nM and everything else at
3–10 µM, a difference of up to about 1,000-fold. **AUC must never be compared across drugs without recomputing on a shared
range** — see [Open questions](#open-questions-for-later-stages).

### Only `L<n>-D<k>-S` tags count as drug wells

The raw file gives a well one row per tag, and a well can carry two tags, so a naive filter
double-counts.

- **Chosen:** keep single-agent library tags matching `^L[0-9]+-D[0-9]+-S$` for drugs, and `NC-1`
  (DMSO) and `B` (blank) for controls; `SELECT DISTINCT` on top.
- **Why:** the regex excludes combination and back-fill tags, and `DISTINCT` removes rows that are
  identical once the tag column has served its purpose. Verified: zero duplicate
  `(plate, position, drug)` rows and zero duplicate `(plate, position, tag)` control rows after
  filtering.
- **Alternative:** deduplicate after loading, in pandas. Rejected because the point of filtering in
  DuckDB is never to materialise the 2 GB file; dedup has to happen inside the scan.

### DuckDB over the 2 GB file, once, to per-drug Parquet

- **Chosen:** one `read_csv` scan in DuckDB writing seven Parquet files (six curve sets plus controls).
- **Alternative:** polars `scan_csv`, or chunked pandas.
- **Why:** DuckDB does the whole thing in SQL with explicit column types and a regex filter, and
  the typed read catches a changed column name loudly. The real decision is the shape, not the
  tool: filter once, commit nothing, and let every later step read small files. Re-running the
  analysis never touches the 2 GB file again.
- **Controls are restricted to plates that actually carry one of the selected drugs**, which is what
  keeps `controls.parquet` at 2 MB instead of a large fraction of the raw file.

### Genotypes from cBioPortal CCLE, with "not profiled" kept distinct from "wild type"

Needed for the stage-5 sensitive-vs-resistant comparisons (BRAF V600 for dabrafenib, ERBB2
amplification for lapatinib, TP53 for nutlin-3a).

- **Chosen:** the cBioPortal API for `ccle_broad_2019`; BRAF restricted to V600 protein changes,
  ERBB2 to discrete copy-number amplification (GISTIC 2), TP53 to any mutation.
- **Why V600 specifically:** dabrafenib is a V600-selective inhibitor. A line with a non-V600 BRAF
  mutation is not expected to respond, so pooling all BRAF mutants would blunt the very effect the
  figure is meant to show.
- **The important part:** a cell line that was never profiled for a gene gets `None`, not `False`.
  Calling unprofiled lines wild type would silently move them into the comparison group and bias
  the test towards the null. 69 of 1,639 lines are unprofiled for mutations and 609 for copy
  number, so this is not a hypothetical.
- **Nullable `boolean` dtype** rather than `object` or a float, so the missingness survives a
  Parquet round trip and cannot be read as `0`.

### `data/` is gitignored; a script reproduces it

2.2 GB does not belong in git. `scripts/download_data.py` is idempotent (it skips files already
present) and verifies each download against `Content-Length`, so a truncated 2 GB download fails
loudly instead of producing a quietly short file.

---

## Stage 2: normalisation and fitting

Evidence in this section comes from `scripts/compare_fit_choices.py`, which fits a fixed random
sample of 600 real curves across all five drugs and prints the per-drug tables quoted below. It
is seeded, so the numbers here can be re-checked with one command. The sample uses docetaxel 1007
only; the second screen (1819) was added later and is not part of this evidence.

### Normalise per plate, against median controls

```
viability = (I_well - median I_B) / (median I_NC-1 - median I_B)
```

- **Chosen:** per-plate, median of controls.
- **Alternatives:** a global normalisation; a trimmed mean; the control mean.
- **Why per plate:** raw intensity scale drifts between plates and scan dates. The DMSO median
  across the 8,004 plates used here runs from about 7,900 to 295,000 — a 37-fold spread. Any
  global normalisation would turn that drift into fake biology.
- **Why the median:** plates carry about 126 DMSO wells and exactly 28 blanks, so the median is
  cheap, needs no trim fraction chosen by hand, and one dead or contaminated well cannot move a
  whole plate. A trimmed mean would do the same job with an extra arbitrary parameter.

### Values outside [0, 1] are kept, never clipped

- **Why:** clipping is a biased estimator of the plateaus. Noise around a true top of 1.0 is
  two-sided; clipping at 1 keeps the downward half and discards the upward half, so the fitted top
  is pulled below the truth and every IC50 read off it shifts. The same argument applies at 0 for
  complete-kill curves. Keeping viabilities slightly above 1 looks untidy on a plot and is the
  statistically honest choice; the bounds in the fitter (top ≤ 1.5, bottom ≥ −0.2) absorb the noise
  instead.

### Plate QC: DMSO CV ≤ 20% and DMSO ≥ 5 × blank

- **Chosen:** GDSC's own style of cutoff, applied per plate, with the count of dropped plates logged.
- **Measured: 0 of 8,004 plates fail.** Reported here deliberately rather than quietly dropped.
  The published raw release has evidently already been cleaned, so on this dataset the rule is a
  **guard, not an active filter** — it earns its place by failing loudly if the toolkit is pointed
  at a dirtier screen, which is the point of shipping it in a reusable package.
- A plate with *missing* controls also fails, by construction (the comparison against a missing
  median is false), so a plate can never be normalised against a control value that does not exist.

### Pool replicate wells across plates; never average before fitting

- **Chosen:** one curve per (drug, cell line), fitting all replicate wells from all of that line's
  plates together. Typically 21 wells: 7 doses × 3 replicates.
- **Alternatives:** fit each plate separately then average the parameters; or average replicates to
  7 points and fit those.
- **Why not average first:** the residuals are what the bootstrap and every confidence interval are
  built from. Averaging 3 wells into 1 point shrinks the apparent noise by √3 and produces
  intervals that are too narrow — confidently wrong is worse than uncertain.
- **Why pooling across plates is legitimate here:** after per-plate normalisation, the
  between-plate variance of dose means (0.0038–0.0065 by drug) is about the same as the
  within-plate variance (0.0034–0.0090). Normalisation has already removed most of the plate
  effect, so a plate term would be modelling noise. If those numbers had differed by a large
  factor, a per-plate random effect would have been necessary.

### Parameterisation and bounds

| Parameter | Bound | Reason |
| --- | --- | --- |
| top | [0.5, 1.5] | normalised data: 1 is DMSO. Below 0.5 is not a plateau, it is a kill |
| bottom | [−0.2, 1.2] | allows noise below zero without allowing nonsense |
| log EC50 | tested range ± 2 | admits "beyond the tested range" without inventing a number |
| h | [0.1, 10] | outside this, shape is not identifiable from 7 doses |

Fitting estimates **log EC50, not EC50**, so the optimiser moves on a scale where a step means a
dilution factor and the bounds are a simple interval.

The ±2 log-unit margin on log EC50 is the key compromise: a hard bound at the tested range would
pile up extrapolated curves exactly at the edge and make them indistinguishable from curves that
genuinely turn over at the last dose. The margin lets an unidentified curve go visibly out of
range, where stage 3's `ic50_extrapolated` flag can censor it honestly. It is wide enough to be
informative and narrow enough to keep the optimiser in a sane region.

### Starting values from a coarse grid, not from the data heuristic

This is the largest departure from the original plan, and it was driven by measurement.

- **Plan's approach:** top = mean of the two lowest doses, bottom = mean of the two highest,
  log EC50 = the dose nearest the midpoint, h = 1 — a single starting point.
- **Measured problem:** on 400 real curves, **10% converged to a worse optimum** than a
  multi-start fit did. The bounded 4PL surface genuinely has local minima at around 7 doses, so a
  single start is a coin flip on hard curves — the ones that matter most.
- **Chosen:** grid-search log EC50 (0.2-unit steps across the bounded range) × h (8 values from 0.1
  to 10), and at each grid point solve top and bottom **in closed form**. With log EC50 and h fixed
  the model is *linear* in the two plateaus, so their least-squares values are an exact 2×2 solve;
  the entire grid is one vectorised matrix product. Then run the optimiser once from the best point.
- **Result:** convergence is **100% on all five drugs** (600 curves), and the fit never reaches a
  worse optimum than 15 random restarts on responsive curves. A single fit costs about 3 ms.
- **Alternative rejected:** several optimiser runs from hand-picked starts. That was the first
  implementation; it was roughly 15× slower and still missed optima the grid finds, because the
  starts were guesses rather than a search.
- `tests/test_fit.py::test_grid_start_escapes_a_minimum_that_traps_a_bad_start` pins the finding
  down: from a deliberately bad corner the optimiser stays stuck, so correctness here rests on the
  start, not on the optimiser rescuing a poor guess.

### `dogbox`, not `trf`

- **Measured:** identical starts and bounds, 400 curves — `trf` reported success on 88%,
  `dogbox` on 99.5%, and `dogbox` was about 3× faster.
- **Why:** `trf`'s interior-point steps stall against the parameter bounds, which this problem hits
  constantly (see below). `dogbox` handles an active bound by design.
- Both reached the same optimum when both converged, so this is about reliability, not accuracy.

### Analytic Jacobian

Supplied in `models.jac4` and checked against central finite differences in the tests. Four extra
lines of algebra for a roughly 3× speed-up and better behaviour near the bounds, where numerical
differencing is least trustworthy. The test is what makes this safe: a hand-derived Jacobian that
is subtly wrong degrades the fit silently.

The curve itself is written with `scipy.special.expit` rather than `1/(1+10**(h*(x-e)))`, so a
steep slope at an extreme dose cannot overflow.

### 3PL by default, 4PL only when it earns it

- **Chosen:** if no dose mean falls below 0.7, fit 3PL (top fixed at 1). Otherwise fit both and
  take the lower **AICc**.
- **Why:** with 7 doses and no lower plateau a 4PL is poorly identified — four parameters chasing
  seven points. Fixing top at 1 is not arbitrary: normalisation *defines* 1 as the DMSO level, so
  it is a measured quantity, not a free parameter.
- **Why AICc rather than AIC:** n is around 21 wells and k is 4–5. The small-sample correction is
  not a nicety at that size; plain AIC under-penalises the extra parameter precisely where the
  extra parameter is least identifiable.
- **Measured:** 3PL is chosen for 516 of 600 curves. The split is biologically sensible — the
  targeted drugs are mostly flat (dabrafenib 86/107 flat, nutlin-3a 97/135) because they only hit
  a sensitive subgroup, while docetaxel, a broad cytotoxic, is mostly responsive (110/132).
- The 0.7 shortcut is on the **dose means**, not single wells, so one noisy well cannot promote a
  flat curve to a 4PL.

### Least squares by default, soft-L1 available

- **Chosen:** ordinary least squares as the default; `loss="soft_l1"` (`f_scale` = 0.1 viability
  units) as a documented option.
- **Measured** on 600 curves: the median change in log10 EC50 is 0.012 — nothing. But the tail is
  real: 3.5% of curves move more than 0.5 of a log unit and 1.3% move more than a full log unit,
  and **71% of the curves that move that far are flat ones**.
- **Interpretation, and why OLS stays the default:** on a flat curve there is no inflection to
  find, so down-weighting a few wells can relocate an EC50 that was never identified in the first
  place. The large moves are a symptom of non-identifiability, not of robustness fixing an
  outlier. Switching the default would hide that behind a number that looks more stable. Those
  curves should be *flagged* (stage 3), not quietly re-fitted. OLS also keeps the residual
  bootstrap and the delta-method intervals mutually comparable, which stage 4 depends on.

### Bounds are checked, not trusted

`scipy` returns parameters sitting on a bound without raising, so "it converged" is not "it fitted".
Measured share of curves whose slope lands within 5% of a bound: 16% (docetaxel) to 77%
(dabrafenib) — concentrated, as expected, in flat curves. That is not a defect to tune away; it is
the honest signal that a flat curve has no identifiable slope, and it is exactly what stage 3's
`slope_at_bound` flag reports. Recording it here so the high flag rates in stage 3 read as
intended behaviour rather than a surprise.

### Small guards

- **Doses are rounded to 2 decimal places in log10 space** when grouping replicates. GDSC uses two
  slightly different dose grids (a well may be 10.0 or 9.9999 µM, 0.01 or 0.009766), which would
  otherwise split one dose into two with one replicate each.
- **At least 5 distinct doses** with finite viability, or `fit_curve` raises. Fewer points than
  parameters-plus-slack is not a fit worth reporting. Raising rather than returning a sentinel
  keeps the failure visible; `fit_many` (stage 3) will catch it per curve and record the reason.

## Stage 3: metrics, QC and scale

Evidence in this section is the full run: `scripts/run_fits.py` fits all 5,336 curves (six curve
sets, every cell line) in about 8 seconds and writes `results/tables/fits.parquet`,
`results/tables/qc_summary.csv` and the figures below. Every number quoted here comes from that
table.

### One row per curve, including the ones that failed

`fit_many()` returns a row for every (drug, cell line) group it was given. A curve that raises
gets `converged = False` and the exception text in `error`, never a missing row.

- **Why:** a table whose row count depends on success quietly turns a fitting failure into a
  missing cell line, and missing data that looks like absent data is how a bias gets published.
  The row count of `fits.parquet` is the curve count, and `fits.parquet` is what project 5 reads.
- **Measured:** 0 curves raised, and 5 of 5,336 (0.1%) failed to converge, spread across four
  drugs. The failures are not systematic.
- Fits run in a process pool above 32 curves, serially below it, because the pool costs more to
  start than a handful of 3 ms fits.

### Two IC50s, reported side by side, never merged

| Column | What it is | When it exists |
| --- | --- | --- |
| `log_ec50` | relative IC50: the inflection point, halfway between top and bottom | always |
| `log_ic50_abs` + `ic50_status` | absolute IC50: where the curve crosses 50% viability | only when the curve gets there |

- **Why both:** the relative IC50 is what GDSC publishes as `LN_IC50` and so is what stage 4 must
  compare against; the absolute IC50 is what a biologist means by "the IC50" and is the one that
  usually does not exist. Reporting one of them as "the IC50" would make the project either
  incomparable or wrong.
- **`ic50_status` is a four-way outcome**, not a boolean: `measured`, `above_max`, `below_min`,
  `not_reached` (bottom stays above 0.5, so there is no crossing at any dose). `not_reached`
  stores NaN, because there is no number to censor; `above_max` and `below_min` keep the
  extrapolated value **and** the label, so a user can see where the curve would have crossed
  without being able to mistake it for a measurement.
- **Measured:** only 33% of curves cross 50% inside the tested doses. For dabrafenib it is 6%,
  with 87% never reaching 50% at all — exactly what a V600-selective inhibitor should look like
  on a panel that is mostly BRAF wild type. **An IC50-only analysis would have thrown away or
  invented two thirds of this dataset**, which is the argument for AUC in one sentence.

### AUC is analytic, and taken over each curve's own tested range

`metrics.auc()` integrates the fitted Hill curve in closed form (`logaddexp`, so a steep slope at
an extreme dose cannot overflow) and divides by the log-dose range, giving mean fitted viability:
0 is a complete kill, 1 is no response.

- **Alternative:** trapezoid over the dose means, which is what many screens report.
- **Why the fitted curve:** the trapezoid inherits every noisy well and is undefined where a dose
  is missing; the integral of the fit is exact, costs nothing, and is the same quantity the
  bootstrap in stage 4 can resample.
- **Why "divided by the range":** it keeps AUC on the viability scale, so 0.9 means "the average
  well was at 90% viability", which is a sentence a reader can check against the plot.
- **Tested against numeric integration** to 1e-3 on three curve shapes (`tests/test_metrics.py`).
- **The range is each curve's own**, so AUC is comparable within a drug and not across drugs. The
  main docetaxel screen's doses sit about 1,000-fold below the others; its AUC of 0.87 and
  nutlin-3a's 0.99 are not two measurements of the same thing. Stage 5 either recomputes on a
  shared range or stays within a drug.

### Emax is the fitted curve at the top dose, not `1 - bottom`

The plan offered both. `bottom` is an extrapolated plateau that most of these curves never reach,
so `1 - bottom` would report an effect at a dose nobody applied. The viability at the highest
tested dose is a quantity the screen actually measured.

### Flags describe, they never act

`qc.add_flags()` adds the six flags to the table and changes no fitted value. Nothing is
re-fitted, clipped or dropped because of a flag.

- **Why:** the thresholds are judgment calls, and a threshold that silently deletes rows is a
  judgment call nobody downstream can see or revisit. Keeping the reasons in the table lets stage
  4 ask whether disagreement with Sanger falls on flagged curves — a prediction it can test only
  if the flagged curves are still there.
- `usable_ic50` is the one convenience column: converged, RMSE in range, slope identified, IC50
  inside the tested doses, CI not too wide. **39% of curves qualify**; the figures draw the rest
  in grey rather than hiding them.

| Flag | Rule | Share | Note |
| --- | --- | --- | --- |
| `no_converge` | optimiser failed or hit its iteration cap | 0.1% | |
| `high_rmse` | RMSE > 0.3 (GDSC's cutoff) | 1 curve of 5,336 | median RMSE is 0.09, the 99th percentile 0.2 — like the plate QC in stage 2, this is a guard, not an active filter |
| `ic50_extrapolated` | either IC50 outside the tested doses | 12–46% | see below |
| `slope_at_bound` | h within 5% of [0.1, 10] | 18–72% | predicted in stage 2: a flat curve has no identifiable slope |
| `wide_ci` | IC50 95% CI spans > 2 log units | not yet measured | needs the stage-4 bootstrap; an unknown width leaves the flag false, and the figure says so rather than showing an empty row |
| `non_monotone` | viability at the top dose more than 0.2 above the curve's minimum | 0.2–20% | |

### `ic50_extrapolated` covers both IC50s

- **Chosen:** flag the curve if the relative IC50 falls outside the tested doses **or** the
  absolute IC50 is censored at a limit.
- **Why not the absolute one alone:** the stage-2 bounds let log EC50 run 2 log units past the
  tested range, so a flat curve can carry a relative IC50 that was never bracketed by a dose while
  its absolute IC50 reads `not_reached` and nothing is censored. 16% of all curves are in exactly
  that position — reported as a number, never measured. They are the curves stage 4 expects to
  disagree with Sanger most.
- **Censoring runs both ways.** Six dabrafenib lines and 15% of the second docetaxel screen cross
  50% *below* the lowest dose tested. A rule that only looked upwards would call the most potent
  curves in the dataset measurements.

### `non_monotone`: the rise is measured at the top dose only

- **Chosen:** mean viability at the highest dose, minus the curve's lowest dose mean, above 0.2.
- **Alternative:** the largest rise anywhere after the minimum, which is the more literal reading
  of "viability rises at high dose".
- **Measured:** the "anywhere" rule flags 15.7% of curves, the top-dose rule 7.7%, and the extra
  curves are overwhelmingly flat ones — nutlin-3a's flat curves go from 38% flagged to 6%. With
  about three wells per dose, a noise bump in the middle of a flat curve clears 0.2 routinely;
  calling that hormesis would bury the real artefacts in noise.
- What survives is specific: 20% of dabrafenib curves and 17% of the second docetaxel screen
  genuinely come back up at the top dose, and almost none of the lapatinib or main docetaxel ones
  do. That is a finding to explain in stage 4, which is what a flag is for.

### Figures: the tested dose range is drawn on every IC50 plot

`src/drc/plot.py` holds the house style and five figures (PNG and SVG in `results/figures/`).
Three of the four headline figures are about IC50 and they answer three different questions; the
fifth is supplementary.

| Figure | Question |
| --- | --- |
| `ic50_by_drug` | Where does each drug's IC50 distribution sit against the doses that were tested, and does an absolute IC50 exist at all? |
| `ic50_waterfall` | Which cell lines are sensitive, and from which rank onwards is the answer extrapolated? |
| `ic50_vs_auc` | Do the two metrics agree, and where does the IC50 stop carrying information? |
| `qc_flags` | How often does each flag fire, per drug? |
| `supp_docetaxel_screens` | Supplementary: do GDSC2's two docetaxel screens measure the same thing? |

### One screen per drug in the figures, with the second one shown separately

The four headline figures run on `io.main_screens(fits)`: docetaxel appears once, as screen 1007.

- **Chosen:** report 1007; keep 1819 fitted in the table and give it one supplementary figure.
- **Alternatives:** show both as if they were two drugs (what stage 1 left in place), pool them,
  or drop 1819 entirely.
- **Why not show both:** a reader scanning the IC50 figures would compare six rows and read
  docetaxel's two as two compounds. They are one compound measured twice, so the panel would
  overweight it and invite a comparison that the dose ranges do not support.
- **Why not pool:** the screens share only **0.6 of a log unit** of dose (1007 runs
  1.2e-5–0.0125 µM, 1819 runs 0.003–3 µM). Pooling would fit one curve to two experiments that
  overlap at one or two dilution steps.
- **Why 1007 and not 1819:** 967 cell lines against 717, a median of 28 wells per curve against 7,
  and **73% of curves usable against 43%** — 46% of the 1819 curves carry an extrapolated IC50
  because its dose range sits above where this drug acts on most lines.
- **Why 1819 stays in the table:** it is a genuine second measurement of 716 shared lines, which
  is exactly what stage 4 needs to put a floor under "how much should two estimates of the same
  thing differ?". Deleting it would throw away the only repeat experiment in the dataset.
- **Measured, on the 716 shared lines** (the supplementary figure): Spearman r = **0.43** on
  relative IC50 and **0.68** on AUC, falling to 0.26 and 0.64 among curves that are usable in
  both. The median AUC differs by 0.37. The same drug, the same cell lines, a different dose
  window, and the numbers do not transfer — which is the general warning about AUC and dose range
  made concrete, and the reason the two screens are never averaged or compared head to head.

- **Every IC50 axis carries the tested dose range as a shaded band**, drawn per drug — the bands
  differ by three orders of magnitude, so a band spanning the whole axis would claim doses a drug
  never saw. A point outside its band is visibly an extrapolation; this is the one convention
  that makes the censoring legible without reading the table.
- **Colour is blue for "inside the tested doses" and grey for "extrapolated"**, and both groups
  are named in a legend, so the distinction never rests on colour alone.
- **The waterfall names the most sensitive lines that are *inside* the range.** Naming the lowest
  points would name curves parked on the fitter's lower bound, which say nothing about potency.
- **`ic50_vs_auc` is the figure that justifies the metric choice**: where the IC50 is a
  measurement the two track each other, and where it is extrapolated the points fan out along
  AUC ≈ 1. The curve is saying "no response"; the IC50 is reporting a position on a slope that
  was never observed.

---

## Open questions for later stages

Recorded here so they are decided deliberately rather than by default.

- **AUC on a shared dose range.** The main docetaxel screen's range sits up to about 1,000-fold
  below the others, so raw AUC is not comparable across drugs, nor between the two docetaxel
  screens. The stage-5 drug-vs-drug comparison needs either a
  recomputed common range or an explicit restriction to within-drug comparisons.
- **Absolute vs relative IC50.** *Settled in stage 3*: both are reported, the absolute one with a
  four-way `ic50_status`, and AUC carries the statistics. 67% of curves have no absolute IC50
  inside the tested doses.
- **`wide_ci` is declared but not yet measurable.** The flag exists in the schema and in the
  figure; it fires only once stage 4 supplies bootstrap intervals. Until then an unknown width
  leaves it false, and both the figure and this table say so, so an empty row is never read as
  "no curve has a wide interval".
- **Expected disagreement with Sanger.** GDSC fits a non-linear mixed-effects model
  (Vis et al. 2016) that borrows strength across cell lines, so its IC50s are shrunk toward the
  drug's typical curve. Per-curve fits will scatter more at the extremes, and most of the
  disagreement should fall on curves carrying `ic50_extrapolated` — a prediction stage 4 can test
  rather than explain away after the fact. Stage 3 sharpens it: 16% of all curves carry a relative
  IC50 that sits outside the tested doses while nothing about them is censored, and those are the
  curves where a shrunk mixed-effects estimate and a free per-curve one must differ most.
