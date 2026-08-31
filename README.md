# Predicting 30-day hospital readmission

Which diabetic inpatients are likely to be back in a hospital bed within 30 days?
US hospitals are penalised under the Hospital Readmissions Reduction Program for
excess 30-day readmissions, and follow-up capacity (a phone call, a pharmacist
review, an early clinic slot) is limited. So the useful question is not "who will
be readmitted" but "given that we can only chase 10% of discharges, which 10%?"

This repo works through that end to end on 100k hospital encounters: cohort
definition, feature engineering from raw ICD-9 codes and admission metadata,
three models of increasing complexity, and an evaluation that reports uncertainty
instead of a single decimal.

Everything runs on a laptop CPU. The full study takes about 29 minutes.

## Data

[Diabetes 130-US hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
from the UCI repository. 101,766 inpatient encounters for 71,518 patients across
130 hospitals, 19 MB, downloaded automatically by `src/data.py`.

The label is `readmitted == "<30"`. Readmissions after 30 days and non-readmissions
are both negatives, which matches how the penalty programme is defined.

Two cohort decisions before any modelling:

- Encounters ending in death or a hospice transfer are dropped (2,423 rows).
  Those patients cannot be readmitted, so scoring them as negatives would teach
  the model that dying is a good outcome.
- Three rows with `gender = "Unknown/Invalid"` go too.

That leaves 99,340 encounters, 69,987 patients, and a 30-day readmission rate of
11.4%.

## Splitting

About 23% of patients have more than one encounter, and those patients account
for 46% of all rows. A plain `train_test_split` would put the same person on both
sides of the wall, so the holdout is drawn with `GroupShuffleSplit` on
`patient_nbr`, and tuning uses `GroupKFold`. Train is 79,567 encounters / 55,989
patients, test is 19,773 / 13,998.

I also ran the experiment I expected to be the headline: fit the same model under
a random row split and see how much AUC the leakage buys. It bought almost
nothing (0.6765 random vs 0.6817 grouped, a gap several times smaller than the
bootstrap interval on either number). The reason is that the model leans on
utilisation counts and discharge destination rather than anything that identifies
a specific person, so seeing patient X in training does not help you score patient
X's other encounter. I kept the grouped split anyway because it is the correct
protocol and it costs nothing, but the honest result is a null.

## Features

48 columns out of the raw 50, built in `src/features.py`. The families that matter:

Diagnoses. `diag_1/2/3` are raw ICD-9 codes with 715, 747 and 786 distinct values.
They get collapsed into nine clinical chapters (circulatory, respiratory, digestive,
diabetes, injury, musculoskeletal, genitourinary, neoplasms, other) using the
grouping from Strack et al. On top of the three chapter columns there are nine
"any of the three diagnoses was X" flags, which is what actually captures
comorbidity, plus a count of distinct chapters.

Utilisation. `number_outpatient`, `number_emergency` and `number_inpatient` cover
the year before admission and carry most of the signal. I give the model a few
views of them: the raw counts, their sum, `log1p(number_inpatient)` for the
logistic model, and the emergency share of prior contact.

Per-day rates. `num_medications`, `num_lab_procedures` and `num_procedures` all
scale with length of stay, so a 15-medication patient means something different
after one day than after ten. Dividing by `time_in_hospital` separates intensity
from duration.

Prior encounters. A cumulative count of how many times this patient has already
appeared, ordered by `encounter_id`. Worth being careful here: the mirror image
of this feature, "how many times does this patient appear later in the file", is
the same one-line groupby and is pure label leakage. Past is a feature, future is
the answer.

Medications. The 23 drug columns become three counts (prescribed, dose increased,
dose decreased) plus `insulin` and `metformin` kept as categories. `examide` and
`citoglipton` are dropped because they are "No" in all 101,766 rows.

Missingness as signal. `A1Cresult` is missing for 83% of encounters and
`max_glu_serum` for 95%, but that is not noise: it means nobody ordered the test.
The same goes for the 49% missing `medical_specialty`. Each gets an explicit
"NotMeasured" / "Missing" level and a binary indicator. `weight` is dropped
outright at 97% missing, and `payer_code` is dropped as billing metadata rather
than clinical information.

Codes to labels. `admission_type_id`, `admission_source_id` and
`discharge_disposition_id` are integer codes spanning 8, 26 and 29 values.
`IDS_mapping.csv` turns them into a handful of readable groups (emergency room vs
referral vs transfer, home vs nursing facility vs another inpatient unit).

The one data-dependent choice, which 12 medical specialties survive as their own
level, is learned on train only inside `FeatureBuilder.fit`.

## Models

Three, deliberately in order of how much you have to defend:

1. Baseline. Logistic regression on five fields a ward clerk could read off the
   chart in thirty seconds: prior inpatient visits, prior emergency visits, length
   of stay, diagnosis count, age.
2. Logistic regression on all 48 features, one-hot encoded with rare levels folded
   together, L2 penalty tuned over `C`.
3. `HistGradientBoostingClassifier` with native categorical handling, tuned over
   learning rate and tree size.

Tuning is a `GridSearchCV` on `GroupKFold(4)` scored by average precision, since
at 11% prevalence PR-AUC tracks what a capacity-limited programme actually cares
about. Neither model is class-weighted or resampled. Rebalancing would not change
the ranking and it would wreck the calibration, and calibrated probabilities are
what let you convert a score into a decision later.

## Results

Held out on 13,998 unseen patients. Intervals are 95% percentile intervals from a
1,000-draw cluster bootstrap that resamples patients, not rows, because encounters
from the same patient are correlated and row-level resampling would report
intervals that are too tight.

| model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| baseline (5 chart fields) | 0.635 [0.621, 0.648] | 0.203 [0.182, 0.228] | 0.0973 |
| logistic + features | 0.669 [0.655, 0.682] | 0.214 [0.192, 0.237] | 0.0964 |
| gradient boosting | 0.682 [0.667, 0.695] | 0.234 [0.209, 0.260] | 0.0954 |

![ROC and precision-recall](reports/figures/roc_pr.png)

The two gaps, tested with a paired bootstrap that resamples the same patients for
both models:

| comparison | ΔAUC | 95% CI | p |
|---|---|---|---|
| features vs baseline | +0.0346 | [+0.0261, +0.0432] | < 0.002 |
| boosting vs logistic | +0.0124 | [+0.0072, +0.0176] | < 0.002 |

No draw out of 1,000 crossed zero in either comparison, which is why p is reported
as a bound rather than a number. The feature work is worth about three times what
the model upgrade is worth, which is the usual ordering and the reason this project
is mostly a feature engineering project.

0.68 is not an impressive-sounding AUC, and it should not be. 30-day readmission
is genuinely hard to predict from administrative data; published models on this
dataset land in the same range. A number much above that would mean I had leaked
something.

### Calibration

![Calibration](reports/figures/calibration.png)

All three models track the diagonal closely across the range where the predictions
actually live (4% to 27%). Boosting has the best Brier score at 0.0954 against
0.0973 for the baseline. The predicted probabilities can be read as probabilities,
which matters if anyone downstream wants to weigh a follow-up call against its cost.

### What it buys you in practice

Rank every discharge by predicted risk and give the follow-up team the top k%:

| reviewed | readmissions caught | precision | lift |
|---|---|---|---|
| 5% | 15% | 0.336 | 3.0x |
| 10% | 24% | 0.278 | 2.4x |
| 20% | 40% | 0.225 | 2.0x |
| 30% | 53% | 0.199 | 1.8x |

![Capacity curve](reports/figures/capacity.png)

At a 10% review budget the team reaches a quarter of the eventual readmissions and
one in every 3.6 people they call comes back within 30 days, against one in nine
if they picked at random. That is the honest sales pitch for a 0.68 AUC model:
useless as a diagnosis, genuinely useful as a triage queue.

### What the model keys on

![Permutation importance](reports/figures/importance.png)

Permutation importance on the test set, measured as the drop in average precision
when a column is shuffled. Prior inpatient admissions dominate everything else,
which is the well-known result on this dataset. Discharge destination is second:
patients sent on to another inpatient facility are already the sick ones.

The logistic coefficients in [reports/odds_ratios.csv](reports/odds_ratios.csv)
tell the same story in units you can quote to a clinician. Discharge to another
inpatient facility carries an odds ratio of 1.61 against the mean, discharge
straight home 0.67, and a primary diagnosis in the diabetes chapter 1.25.

## Limitations

The data stops in 2008 and coding practice has moved to ICD-10, so the diagnosis
mapping would need rewriting before any of this touched a live system.
Readmissions to a different hospital are invisible here, which means the label
undercounts and the model is really predicting "readmitted to one of these 130
hospitals". And I have not audited subgroup performance by race or age, which is
the first thing I would do before anyone acted on the scores.

## Running it

```bash
pip install -r requirements.txt
python src/run.py           # about 29 minutes on 8 CPU threads
python src/run.py --quick   # smaller grids and fewer bootstrap draws
```

The data downloads itself into `data/raw/` on first run. Figures land in
`reports/figures/`, every number quoted above is in `reports/metrics.json`, and
[notebooks/run_on_kaggle.ipynb](notebooks/run_on_kaggle.ipynb) runs the same thing
in a free Kaggle CPU session.

```
src/data.py       download, cohort definition, the two split rules
src/features.py   ICD-9 grouping and the feature table
src/models.py     the three pipelines
src/evaluate.py   metrics, cluster bootstrap, figures
src/run.py        orchestration
```

## Reference

Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*,
BioMed Research International. Source of the dataset and of the ICD-9 chapter
grouping used here.
