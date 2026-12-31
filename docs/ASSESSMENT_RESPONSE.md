# Response to the repository assessments

Two reviews were received on 2026-12-25: a documentation-level one (part 1) and a code-level one (part 2).

# Part 1: initial assessment

The assessment reviewed the documentation only and listed ten questions (G1-G10) to check against the source. This is
that check, done on 2026-12-25 against commit `1770bcf`. It was made by Claude Code, which also wrote much of this
code, so it is **not an independent audit**.

**Result:** the documented parts exist and are tested, but the check found real gaps. The clear ones are fixed in the same
change as this document. Four remain open.

## Problems found and fixed

| # | Problem | Fix |
|---|---|---|
| 1 | `daytrader train` with default settings trained and tested on the locked holdout (2026-10-01 onward) | `ml/train.py` drops it first, and stops if nothing is left |
| 2 | The dashboard, emails, explanations and docs described the model score as after costs or did not say. The saved model is trained **before** costs | Each score carries its own label (`SCORE_LABELS` in `ml/model.py`) |
| 3 | A stored score kept only its top 6 inputs, rounded, so it could not be recomputed | All inputs and the model file's hash are stored with the score |
| 4 | Saved models did not record code revision, data version, settings or library versions | Added to `meta.json`; a model file that doesn't match its hash is refused |
| 5 | Cached experiment data was reused even if the experiment's settings had changed | A build record is checked; a mismatch stops the run |
| 6 | The audit log was append-only by convention only | SQLite triggers refuse updates and deletes (`proposals/db.py`) |
| 7 | A share size changed at approval was not in the audit log | The old and new size are in the event note |
| 8 | Probabilities were shown without checking them | Training reports Brier score and predicted vs actual rates |
| 9 | The docs said the holdout was never looked at (#79) | Corrected in three documents |

## The ten questions

| ID | Status | Evidence |
|---|---|---|
| **G1** Code matches docs | Mostly verified | Every module in the architecture map exists. The backend and frontend tests pass. Not exercised here: real Gmail and a full live paper day (#30-#33) |
| **G2** Point-in-time data | Mostly verified | Bars are timezone-aware; naive times are refused. Index membership is by date from R8 on. Causality tests cover indicators, features and research signals. Limits: price caches don't store when they were downloaded, and the 109-name universe was picked from today's large stocks |
| **G3** Reproducible records | Gaps fixed | Fixes 3-5. Older models and cached datasets don't have these records |
| **G4** Leakage | One serious gap fixed | Fix 1. Splits are by day in time order, and intraday trades end the same day, so labels don't overlap across days |
| **G5** Simulation limits | Documented | Next-bar fills, slippage, gaps and stop-before-target were already modelled. What is left out is now listed in `ARCHITECTURE.md` |
| **G6** Audit integrity | Gaps fixed | Fixes 6-7. Status changes and their audit event are saved together. The triggers stop code and mistakes, not someone who edits the database file |
| **G7** Probabilities | Now measured | See below |
| **G8** Drift monitoring | **Missing** | Shadow signals are scored daily, but nothing compares live inputs or results with training, and there are no alerts or retraining rules |
| **G9** News, sentiment, macro, analysts | Clarified | SEC 8-K times and Alpaca headlines: research only. Earnings dates: a hand-kept file. Sentiment, macro data and analyst commentary: absent |
| **G10** Consistent docs | Fixed where found | Fixes 2 and 9. Issues #30-#33 stay open on purpose: the code exists, the live checks don't |

## Are the model's probabilities right?

The same model type and settings were retrained without the holdout and tested on 730 setups from 2026-08-05 to
2026-09-30:

- On average it was close: it predicted 15.9% and 18.2% reached the target.
- **It was most wrong when most confident:** for its top tenth (73 setups), it predicted 41.7% and 26.0% happened.
- It was barely better than always guessing the average rate (Brier skill +0.02).

The displayed probability is a rough ranking, not a reliable chance of success. This is one short period.

## Reported results (section 5 of the assessment)

The figures quoted there (-0.140R over 62,256 setups; AUC around 0.527-0.530) match `RESEARCH.md`. They were not recomputed
for this check. The assessment's reading is right: no validated advantage has been shown.

## Still open

| Gap | Why it matters | When |
|---|---|---|
| Drift monitoring (G8) | A model can go stale unnoticed | Before any strategy or model is relied on |
| Live data gaps | After a dropped connection, missed bars are not refilled, so VWAP and volume can be off until the app restarts | Before relying on live signals or the shadow record |
| Replace the saved model | It was trained on holdout data and before costs. It is only used to grade shadow signals today | With the next model |
| Real-world checks (#30-#33) | Gmail delivery and a full paper day have not been confirmed | Needs the owner |

# Part 2: code-level audit

This audit read the source but ran nothing. Each finding below was checked against the code and, where possible, by
running it. **Its main finding (G1) was correct, and part 1 had missed it.**

| ID | Verdict | What was found or done |
|---|---|---|
| **G1 / M1** Tested model differs from saved model | **Correct, fixed** | The `net_*` training averaged 5 models for its test, threshold and calibration, but saved only the first. All 5 are now saved and averaged the same way, and a test checks that the saved scorer gives the tested scores. No saved model was affected: the only one here comes from the older single-model path |
| **G2 / M3, M4, M7** Can't reproduce from the ZIP | Correct, partly fixed | New models and datasets record code revision, data hash, settings and seeds. The price data is too large for the repository and is not published, so an outside reviewer still can't rerun the research |
| **G3 / M5** Holdout | Correct, but the audit missed a leak | The log does show no holdout runs. However, the older training command read the holdout, and the first model was tested on it (part 1, fixes 1 and 9). "Untouched" is only true of the research rounds |
| **G4 / M2** Threshold picked on the same data it is scored on | Correct, already handled | The code labels that number optimistic, and the command prints only the separate TEST result |
| **G5 / M6** Costs are assumed, not measured | Correct, open | There are no paper fills yet to compare against. `ARCHITECTURE.md` lists what the simulation leaves out |
| **M8** Two kinds of score | Correct, fixed | Each score has its own label (part 1, fix 2) |
| **G6** Explanation checker is basic | **Correct, improved** | Five deliberately wrong explanations all passed the old checker. It now also rejects the wrong direction, swapped entry, stop or target, "all checks passed" when one failed, the wrong dollar loss, a model driver said to push the score the wrong way, and more forms of prediction and advice. The local model made the last two mistakes in real runs. It is still a set of rules: a wrong statement in other words can pass, so the recorded checks and numbers are what to trust. Fallback reasons were already stored with each proposal, but nothing summarises them |
| **G7** Drift and model retirement | Correct, open | Same as G8 in part 1 |
| **G8** CI checks | Partly fixed | CI now checks for syntax errors, undefined names and unused code (`ruff`). This exposed a `r8-report --out` option that did nothing, now fixed. `security.yml` now scans for committed secrets, known holes in packages and unsafe code (CodeQL) on every pull request and weekly. A backend type check is still missing |
| **G9** Real broker behaviour | Correct, open | Duplicate submits, partial fills, restarts and early closes have mocked tests. A real paper session is still needed (#32, #33) |

## First scans (2026-12-25, repeated 2026-12-31 and now automatic)

- **Secrets:** a search of the git history for Alpaca and GitHub key patterns found only the fake key in a test. `.env` was never committed. On 2026-12-31 gitleaks found nothing in all 104 commits on every branch.
- **Frontend packages:** no known vulnerabilities.
- **Backend packages:** one, in LightGBM 4.7.0 (CVE-2026-92786). A crafted model file can corrupt memory. 4.7.0 is the
  latest release, so there is no fix to install. The app only loads models made on this machine, and files that don't
  match their recorded hash are refused before loading. Models saved before hashes existed are not protected. **Don't
  load a model file from anyone else.**
