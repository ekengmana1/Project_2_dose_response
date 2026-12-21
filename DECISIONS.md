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

`screened_compounds_rel_8.5.csv` is a catalogue of every compound Sanger has screened across
**both** GDSC1 and GDSC2, so some compounds appear more than once, at different screening sites
or dose ranges. An entry being listed there does not mean it was screened in GDSC2.

| Compound | Chosen | Also in the compound list | Why |
| --- | --- | --- | --- |
| Dabrafenib | 1373 | — | only ID |
| Lapatinib | 1558 (Sanger) | 119 (MGH) | **forced:** 119 is not in GDSC2 — no raw wells, no fits |
| Cisplatin | 1005 | 1496 | **forced:** 1496 is not in GDSC2 — no raw wells, no fits |
| Nutlin-3a | 1047 (listed as "Nutlin-3a (-)") | — | only ID; the (-) enantiomer is the active one |
| Docetaxel | 1007 | 1819 | **a real choice:** 967 cell lines vs 670, and a wider range (1.2e-5–0.0125 µM vs 0.003–3 µM) |

**This costs no data.** All five compounds are fitted in full, cisplatin and lapatinib included:
cisplatin 1005 covers 760 cell lines (54,600 wells) and lapatinib 1558 covers 966 (28,791 wells),
which is every cell line GDSC2 screened them on. IDs 119 and 1496 are GDSC1-era catalogue entries:
they have **zero rows in the GDSC2 raw file as well as zero fitted curves**, so there is nothing
to fit from and nothing to validate against. They are listed here only to record that the
duplicate names in the compound file were checked rather than ignored.

Only docetaxel was a genuine judgment call, and there both IDs are real GDSC2 screens. It went to
1007 for coverage, since more cell lines means more power in the stage-5 comparisons.

Note the dose scale: docetaxel is tested around 10 nM and the others around 1–10 µM, roughly a
1,000-fold difference. **AUC must never be compared across drugs without recomputing on a shared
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

- **Chosen:** one `read_csv` scan in DuckDB writing six Parquet files (five drugs plus controls).
- **Alternative:** polars `scan_csv`, or chunked pandas.
- **Why:** DuckDB does the whole thing in SQL with explicit column types and a regex filter, and
  the typed read catches a changed column name loudly. The real decision is the shape, not the
  tool: filter once, commit nothing, and let every later step read small files. Re-running the
  analysis never touches the 2 GB file again.
- **Controls are restricted to plates that actually carry one of the five drugs**, which is what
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
is seeded, so the numbers here can be re-checked with one command.

### Normalise per plate, against median controls

```
viability = (I_well - median I_B) / (median I_NC-1 - median I_B)
```

- **Chosen:** per-plate, median of controls.
- **Alternatives:** a global normalisation; a trimmed mean; the control mean.
- **Why per plate:** raw intensity scale drifts between plates and scan dates. The DMSO median
  across the 7,114 plates used here runs from about 7,900 to 295,000 — a 37-fold spread. Any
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
- **Measured: 0 of 7,114 plates fail.** Reported here deliberately rather than quietly dropped.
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

---

## Open questions for later stages

Recorded here so they are decided deliberately rather than by default.

- **AUC on a shared dose range.** Docetaxel's range sits about 1,000-fold below the other four, so
  raw AUC is not comparable across drugs. The stage-5 drug-vs-drug comparison needs either a
  recomputed common range or an explicit restriction to within-drug comparisons.
- **Absolute vs relative IC50.** With 3PL chosen for most curves and bottom often above 0.5, the
  absolute IC50 frequently does not exist. It must be stored as censored ("> max dose"), not as a
  number, and AUC should carry the statistics.
- **Expected disagreement with Sanger.** GDSC fits a non-linear mixed-effects model
  (Vis et al. 2016) that borrows strength across cell lines, so its IC50s are shrunk toward the
  drug's typical curve. Per-curve fits will scatter more at the extremes, and most of the
  disagreement should fall on curves carrying `ic50_extrapolated` — a prediction stage 4 can test
  rather than explain away after the fact.
