# Bad-channel rule (24 December 2026)
Status: median reference in use; kept after comparison.

Scope: scalp channels, task periods (up to 1 s after each tone or square), per run.
A participant's bad channels are those found in any run.

Criteria (PREP, pyprep defaults): flat or missing; amplitude robust z > 5;
high-frequency noise robust z > 5; correlation < 0.4 in more than 1% of 1 s windows.

Changes from PREP:
- median reference for detection only (saved data keep the original reference)
- Fp1, Fpz, Fp2, AF3, AF4 are not bad for amplitude alone (chosen after Phase 4 checks)
- no RANSAC test
All choices were made before any decoding.

## sub-004, median reference
2 runs, 0 bad channels, event error 0.0 ms, run SD ratio 1.01,
pattern correlation 0.99. Tests: 7 passed.

## How the comparison will be decided (written before the results)
- Same function and thresholds; only the median subtraction differs.
- Inspect every disputed channel in the figures.
- Keep the median unless the disputed channels show the original reference judges them better.
- Neither the number of flags nor any decoding score is a reason.

## Comparison result
Stopped early for time: first 5 recordings in file order (4 participants),
not chosen by result. 1 same, 4 different.
Median only: sub-001 FC5 (supported), sub-002 T8 (mostly), sub-003 CP5 (supported),
T7 (weakly), C3 (cannot judge from amplitude).
Original only: sub-004 run-02 AF4, F8 (steady, likely eye activity).
Decision: keep median.
To check in Step 5.3: noise in attend-auditory vs attend-visual blocks.
Exclusions confirmed (24 Dec 2026): 7 of 49 have over 6 bad channels.
Primary N = 42; all 49 exploratory. T7/T8 fail correlation in 35/33; cause unknown.
