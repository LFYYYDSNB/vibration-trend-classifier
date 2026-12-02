[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/LFYYYDSNB/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/LFYYYDSNB/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration trend classification and onset estimation

Entry for the [make.fun bounty "Vibration Trend Classification and Onset Estimation"](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20, winner-take-all). One program classifies an irregularly sampled
vibration series and estimates when its baseline changed, if it did.

## How to run

Python 3.13, standard library only, no dependencies. It reads one UTF-8 JSON
line from the `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes
one JSON line to the matching `.out` in `MAKEFUN_OUTPUT_DIR`:

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
```

Input: `{"timestamps": [...], "values": [...]}` — equal-length arrays of 4–30000
readings, strictly increasing elapsed days in [0, 3650], positive amplitudes.
Output: exactly `{"label": ..., "onset_time": ...}` where `label` is one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, and `onset_time` is a finite number inside the input
time range for a change, otherwise `null`.

## Method (all in log space)

1. **Floor/active split.** The largest gap in the sorted log-values separates
   inactive floor readings from the operating level, accepted only if the
   lower group really is far below the operating level and the series ends
   at the operating level (so a step's pre-level or a spike's baseline is
   never mistaken for floor). A local pass then drops any reading far below
   its local active median, skipping windows that span a large jump.
2. **Rules A / B / C for `insufficient_data`.** Fewer than 15 active readings,
   or an active span under 14 days, takes precedence regardless of shape.
   A clear upward departure only at the very end, with 2–5 elevated active
   readings and under 7 days from the departure midpoint to the last active
   reading, is also insufficient data. Confirmed changes need ≥6 readings
   before the onset spanning ≥10 days and ≥7 at/after it spanning ≥14 days;
   active readings are counted including glitches, per the brief.
3. **Onset.** A robust level curve (sliding median of 7 active readings,
   glitches removed) is scanned for the first reading that jumps above the
   trailing envelope (90th percentile of the last 20 raw readings) by a
   margin and stays above it — median of the next 5 level readings above
   the threshold, at least 2 of them within 7 days, and at least 4 of the
   next 7 raw readings clearly above the envelope (rejects brief restart
   transients). A marginal crossing that only just clears the threshold
   must still be elevated 5+ days later (rejects cycle peaks). A spike-like
   candidate whose peak level also appears as a sustained block in ≥2
   separate intervals is a recurring operating level, not a new change.
   If the envelope finds nothing, a two-piece linear fit is the fallback
   for a slow linear rise. A late envelope onset for a linear rise is
   refined by fitting a line to the post-onset level curve and
   extrapolating it back to the baseline; the crossing time itself is
   reported, since the midpoint of a wide sampling-gap bracket would
   amplify a small crossing error.
4. **Classification.** A spike is a peak that stands clearly above the
   post-onset plateau (median) and an end level that keeps at most half
   of the peak elevation above the baseline — the plateau test stops a
   small step with a big cycle being called a spike, and the peak test
   stops a spike whose post-onset readings are mostly recovery being
   called a step. Otherwise a still-climbing post-onset slope is a
   `sustained_rise` (slope fitted from 5 days after the onset, so a
   step's finite ramp or overshoot does not masquerade as a rise),
   else `step_stable`.

## Verification

Scores **8/8 on the kit's 8 public dev examples** with the kit's own
checker (`node examples/reference/checker/main.ts`): onsets within the
checker's ±4-day bracket tolerance on every change case, including the
exact midpoint on dev-4. Also stress-tested on 28 synthetic series built
to mimic the brief's temporary effects (inactive floors, restart
transients, isolated glitches, weekly cycles, recurring operating levels,
gaps, accelerating / two-stage / slowing rises, ramp and overshoot steps,
rule A/B/C tails): 22/28 pass the same checker; the remaining 6 are
aggressive edge cases (very steep rises, rises detected late after long
sampling gaps, a ramp step across a 14-day gap, one recurring-block false
positive). Two runs on the same input write byte-identical output.
