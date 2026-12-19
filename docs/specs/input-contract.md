# Shared input and validation contract

This contract applies to new public APIs. Existing modules can migrate
incrementally without changing notebook behavior silently.

## Tabular data

- Preserve DataFrame column names, order, and row indices in outputs where the
  output still represents the same rows. Reject duplicate feature names.
- If `X` and `y` are pandas objects, require identical indices in the same
  order before fitting or scoring. Report shape mismatches explicitly.
- Declare each API's missing-data policy. Modeling functions that require
  complete numeric inputs reject `NaN` and infinities. Missing-data diagnostics
  may accept `NaN`, but still reject infinities in observed numeric values.
- Fit learned transforms, imputers, feature selectors, and calibration steps
  on their stated training partition only. Call `transform` or `predict` on
  validation and test partitions; do not refit there.
- For independent rows, use shuffled or stratified folds as appropriate. If
  rows share subjects, households, sites, or another group, use a group-aware
  splitter so a group cannot appear in both training and validation. Do not
  silently treat a `groups` argument as ordinary shuffled CV.

## Time-ordered data

- Use a unique, increasing `DatetimeIndex` for time-series APIs. Reject missing
  timestamps and values unless an API explicitly handles them.
- Keep training observations before validation/test observations. Describe
  horizons and gaps as observation counts or elapsed durations, never both.
- Require an explicit calendar frequency or future index when irregular
  timestamps do not determine future dates. Fourier terms must state whether
  their period is elapsed time or observation count, and preserve the phase
  anchor across chunks.
- Any model or residual baseline used for evaluation is fitted on past rows
  only. Keep the final test segment untouched during selection.

## Reporting

- Keep fitted-model inference (for example OLS coefficient intervals, AIC/BIC,
  adjusted R²) separate from held-out predictive metrics.
- State the estimand and assumptions for each test or interval. A diagnostic
  association cannot prove a missing-data mechanism; a conformal coverage
  statement requires its calibration split and exchangeability assumptions.
- Return explicit status or informative exceptions for invalid inputs and
  solver failures. A mixed-integer optimizer does not report LP shadow prices.
