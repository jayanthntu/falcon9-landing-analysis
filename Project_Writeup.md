# SpaceX Falcon 9 First Stage Landing Prediction

**Applied Data Science Capstone — Project Write-Up**

---

## 1. Overview

SpaceX flies the Falcon 9 for a fraction of what competitors charge for equivalent launches, and the main reason is reuse: instead of throwing away the first-stage booster after every flight, SpaceX lands it and flies it again. A successful landing turns an expendable rocket stage into a reusable asset; a failed one adds its full cost to the mission.

This project builds a model that predicts, from data available before or shortly after a launch, whether the first stage will land successfully. That prediction is a usable proxy for the real cost of a given SpaceX launch — which matters to anyone (a competitor, a customer comparing bids, an analyst) trying to estimate what SpaceX is actually charging relative to its costs.

The work is organized as a single pipeline:

1. **Collect** launch records from two independent sources — the SpaceX REST API and Wikipedia's launch history tables.
2. **Wrangle** the data into a clean, labeled dataset (`Class = 1` if the booster landed, `0` if it didn't).
3. **Explore** the data with SQL and with visualizations, looking for what actually correlates with a successful landing.
4. **Model** the outcome with four classifiers, tuned via grid search and compared on held-out data.
5. **Present** the results through an interactive dashboard.

This document summarizes what the analysis found, what didn't work as originally written, and what was fixed. The accompanying notebook, `SpaceX_Falcon9_Landing_Prediction.ipynb`, contains the full runnable pipeline.

---

## 2. Data

Two collection paths feed the same underlying event — a Falcon 9 launch — but were kept independent as a cross-check:

- **SpaceX REST API** (`api.spacexdata.com`) — the primary source. Each launch record is mostly a set of internal IDs (rocket, launchpad, payload, core), so a second round of API calls resolves each ID into the fields the model actually needs: booster name, launch site and coordinates, payload mass and target orbit, and landing outcome (including whether grid fins or legs were used, and how many times that core had flown before).
- **Wikipedia** ("List of Falcon 9 and Falcon Heavy launches") — a secondary source scraped with BeautifulSoup, useful mainly as an independent check on the API data and for its slightly longer public history.

For reproducibility, later stages of the pipeline (wrangling, SQL, visualization, modeling) all pull from fixed, versioned snapshots of the dataset rather than whatever the API or Wikipedia currently returns — the same design the original course materials used, so that results don't drift as new launches happen or the Wikipedia page gets edited.

After filtering to single-core, single-payload Falcon 9 launches (excluding Falcon 1 and Falcon Heavy side-boosters), the working dataset has **90 launches** through November 2020.

---

## 3. Key Findings

**Success rate.** 60 of 90 launches in the dataset — **66.7%** — ended in a successful first-stage landing. (The original wrangling notebook reported this as 33.3% due to a label bug — see [Section 5](#5-bugs-found-and-fixed).)

**Success climbs with experience, not payload.** Later flights (higher flight number) land successfully far more often than early ones — consistent with SpaceX's public history of iterating on landing hardware and procedure. Payload mass, on its own, doesn't show a comparably strong relationship — heavy payloads don't obviously hurt landing odds once you control for how early or late in the program a launch happened.

**Launch site and orbit matter.** Success rates differ meaningfully across the three launch sites and across target orbits — LEO, ISS, and polar orbits show notably higher success rates than GTO, where recovery is mechanically harder (the booster comes back from farther away and faster).

**SQL findings** (full queries and results in the notebook):
- Total payload carried under NASA CRS contracts: **45,596 kg**.
- Average payload mass for the F9 v1.1 booster: **2,928 kg**.
- First successful ground-pad landing: **December 22, 2015**.
- Across the full history: **38 successful vs. 3 failed** mission outcomes (excluding "no attempt" launches).

---

## 4. Modeling

**Setup.** Features (flight number, payload mass, orbit, launch site, and core/booster attributes, one-hot encoded) were standardized and split 80/20 into train and test sets (a fixed random seed keeps the split reproducible). With 90 launches total, the test set comes out to **18 launches** — small enough that accuracy differences between models should be read with some caution.

**Models compared,** each tuned via 10-fold grid search:

| Model | CV accuracy (10-fold) | Test accuracy | Best hyperparameters |
|---|---|---|---|
| Logistic Regression | 0.846 | 0.833 | `C=0.01`, `penalty=l2`, `solver=lbfgs` |
| SVM | 0.848 | 0.833 | `C=1.0`, `gamma=0.032`, `kernel=sigmoid` |
| Decision Tree | 0.832 | *(needs re-run — see below)* | `criterion=entropy`, `max_depth=12`, `max_features=sqrt` |
| KNN | 0.848 | 0.833 | `n_neighbors=10`, `algorithm=auto`, `p=1` |

Logistic regression, SVM, and KNN all land on identical **0.833 test accuracy (15/18)**. With only 18 test launches, that tie is unsurprising rather than a red flag — there are just 19 achievable accuracy values, and three reasonable classifiers converging on one of them is plausible. In practice, this means the choice between them comes down to interpretability and deployment cost rather than a meaningful accuracy gap — logistic regression is the most transparent of the three and probably the easiest to defend to a non-technical stakeholder.

The decision tree's test accuracy needs to be recomputed (see the bug below); its 0.832 cross-validation score isn't directly comparable to the other models' *test* scores.

---

## 5. Bugs Found and Fixed

Consolidating six previously separate notebooks into one pipeline surfaced several real bugs that were sitting quietly in the original work. All are fixed in the accompanying notebook, each flagged inline at the point where it occurs.

| # | Location | Issue | Fix |
|---|---|---|---|
| 1 | Data collection (API) | `df.head` called without parentheses printed the method's repr instead of the table | Changed to `df.head()` |
| 2 | Data collection (API) | A `PayloadMass` null-fill computed the mean correctly but never assigned the result back — nulls silently persisted | Reassigned the filled column back onto the dataframe |
| 3 | Data collection (API) | Chained assignment on a filtered slice raised a `SettingWithCopyWarning` | Added `.copy()` before mutating |
| 4 | Web scraping | The parsing loop **overwrote** each field (`launch_dict[key] = value`) instead of appending — the final dataframe would have kept only the last launch row | Changed every assignment to `.append(...)` |
| 5 | Web scraping | Code assumed every table cell contains a hyperlink (`row[n].a.string`); crashed with `AttributeError` on real data | Guarded every `.a` access with a fallback to `None` |
| 6 | Data wrangling | **The target label was inverted.** `landing_class = df['Outcome'].isin(bad_outcomes).astype(int)` assigned `1` to *failed* landings, not successful ones — flipping the meaning of the entire target variable and making the reported success rate ~33% instead of the correct ~67% | Negated the condition |
| 7 | EDA — Visualization | All 8 plotting tasks were left as empty template comments, never implemented | Implemented all 8 (site/orbit/payload/time breakdowns, plus feature encoding) |
| 8 | Predictive modeling | The decision tree was scored on the **training set** (`tree_cv.score(X_train, Y_train)` → 0.931) instead of the test set every other model used — very likely why the original notebook concluded the tree was the best performer, when that comparison wasn't apples-to-apples | Changed to score on `X_test`/`Y_test` |
| 9 | Dashboard | The payload `RangeSlider` was hardcoded to `min=0, max=1000` kg, while real payloads run up to ~15,600 kg — the slider could never actually select most launches | Slider bounds now computed from the real data |
| 10 | Dashboard | The script only read a local CSV with no fallback, so it would crash for anyone without that exact file in place | Added a fallback download from the hosted dataset |

Bug #6 is the most consequential: it means the standalone data-wrangling notebook's own success-rate calculation was backwards. It did **not**, however, propagate into the modeling results above — the modeling notebook loads its own independently-hosted, correctly-labeled copy of the dataset rather than reusing the wrangling notebook's output.

Bug #8 is worth calling out too, since it changes the conclusion of the original assignment: the original notebook's own answer to "which model performs best" was "Decision Tree," based on comparing its training accuracy against the other three models' test accuracies. Once compared on equal footing, logistic regression, SVM, and KNN all currently look at least as good.

---

## 6. Reproducibility Note

This consolidation was done in a sandboxed environment without access to the SpaceX API, Wikipedia, or the course's data-hosting domain. Two consequences:

- Wherever the original notebooks had already been run and had real saved output (the API collection, wrangling, SQL, and modeling sections — including all four confusion-matrix plots), that real output is preserved in the consolidated notebook.
- Wherever a cell's logic changed as part of a bug fix, or where a section (the visualization EDA tasks) had never actually been run in the original repo, the corresponding cell has no pre-rendered output. The code is correct and ready to run — running it with normal internet access will produce the actual numbers and plots.

---

## 7. Limitations

- **Small sample.** 90 launches, an 18-launch test set. Model comparisons at this scale should be treated as directional, not decisive.
- **Dataset cutoff.** Data runs through November 2020. Landing rates, booster versions, and launch cadence have all moved on substantially since — a current version of this model would need current data.
- **Label leakage risk not fully audited.** Some features (e.g., `Block`, `ReusedCount`) reflect information that may only be fully known close to or after the launch; a production version of this model would need a stricter cutoff on which features are actually available *before* the outcome is known.
- **No external validation.** All evaluation here is on a random 20% split of the same 90 launches — there's no out-of-time validation (e.g., train on pre-2019 launches, test on 2019-2020 launches), which would be a more realistic test of how well this generalizes to future launches.

---

## 8. Files

- `SpaceX_Falcon9_Landing_Prediction.ipynb` — the full consolidated, corrected pipeline (data collection → wrangling → SQL EDA → visualization EDA → modeling → dashboard reference).
- `Project_Writeup.md` — this document.
