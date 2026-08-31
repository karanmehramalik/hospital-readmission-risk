"""Run the whole study: split, tune, evaluate, and write out figures.

    python src/run.py            # full run
    python src/run.py --quick    # smaller grids, fewer bootstrap draws
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, GroupKFold

import evaluate as ev
from data import load_cohort, split_by_patient, split_by_row
from features import FeatureBuilder
from models import make_baseline, make_gbm, make_logistic

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def tune(estimator, grid, X, y, groups, folds, n_jobs):
    search = GridSearchCV(
        estimator, grid, scoring="average_precision",
        cv=GroupKFold(n_splits=folds), n_jobs=n_jobs, refit=True,
    )
    search.fit(X, y, groups=groups)
    return search


def leakage_experiment(cohort, params, seed=42):
    """Same model, same seed, only the split rule changes."""
    scores = {}
    for label, splitter in [("patient-level split", split_by_patient),
                            ("random row split", split_by_row)]:
        train, test = splitter(cohort, seed=seed)
        builder = FeatureBuilder().fit(train)
        model = make_gbm(**params).fit(builder.transform(train), train["y"])
        p = model.predict_proba(builder.transform(test))[:, 1]
        scores[label] = ev.score(test["y"], p)["roc_auc"]
    return scores


def main(quick=False):
    started = time.time()
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    cohort = load_cohort()
    train, test = split_by_patient(cohort, test_size=0.2, seed=42)
    print(f"\ntrain {len(train):,} encounters / {train['patient_nbr'].nunique():,} patients")
    print(f"test  {len(test):,} encounters / {test['patient_nbr'].nunique():,} patients")

    builder = FeatureBuilder().fit(train)
    X_train, X_test = builder.transform(train), builder.transform(test)
    y_train, y_test = train["y"].values, test["y"].values
    groups = train["patient_nbr"].values
    print(f"design matrix: {X_train.shape[1]} columns "
          f"({len(builder.numeric)} numeric, {len(builder.categorical)} categorical)")

    folds = 3 if quick else 4
    n_boot = 200 if quick else 1000
    logistic_grid = {"clf__C": [0.1, 1.0]} if quick else {"clf__C": [0.03, 0.1, 0.3, 1.0]}
    gbm_grid = (
        {"clf__learning_rate": [0.05]} if quick else
        {"clf__learning_rate": [0.03, 0.06], "clf__max_leaf_nodes": [15, 31]}
    )

    print("\ntuning logistic regression ...")
    logistic = tune(make_logistic(), logistic_grid, X_train, y_train, groups, folds, -1)
    print(f"  best {logistic.best_params_}  cv PR-AUC {logistic.best_score_:.4f}")

    print("tuning gradient boosting ...")
    gbm = tune(make_gbm(), gbm_grid, X_train, y_train, groups, folds, 2)
    print(f"  best {gbm.best_params_}  cv PR-AUC {gbm.best_score_:.4f}")

    baseline = make_baseline().fit(X_train, y_train)

    preds = {
        "baseline (5 chart fields)": baseline.predict_proba(X_test)[:, 1],
        "logistic + features": logistic.predict_proba(X_test)[:, 1],
        "gradient boosting": gbm.predict_proba(X_test)[:, 1],
    }

    test_groups = test["patient_nbr"].values
    results = {}
    print("\nheld-out performance (95% CI from a patient-level bootstrap)")
    for name, p in preds.items():
        metrics = ev.score(y_test, p)
        ci = ev.bootstrap_ci(y_test, p, test_groups, n_boot=n_boot)
        metrics["roc_auc_ci"], metrics["pr_auc_ci"] = ci["roc_auc"], ci["pr_auc"]
        results[name] = metrics
        print(f"  {name:<26} ROC-AUC {metrics['roc_auc']:.4f} "
              f"[{ci['roc_auc'][0]:.4f}, {ci['roc_auc'][1]:.4f}]   "
              f"PR-AUC {metrics['pr_auc']:.4f} "
              f"[{ci['pr_auc'][0]:.4f}, {ci['pr_auc'][1]:.4f}]   "
              f"Brier {metrics['brier']:.4f}")

    comparisons = {
        "gbm vs logistic": ev.paired_bootstrap(
            y_test, preds["gradient boosting"], preds["logistic + features"],
            test_groups, n_boot=n_boot),
        "logistic vs baseline": ev.paired_bootstrap(
            y_test, preds["logistic + features"], preds["baseline (5 chart fields)"],
            test_groups, n_boot=n_boot),
    }
    print("\npaired bootstrap on the AUC difference")
    for name, stat in comparisons.items():
        print(f"  {name:<22} delta {stat['delta_auc']:+.4f} "
              f"[{stat['ci'][0]:+.4f}, {stat['ci'][1]:+.4f}]  p = {stat['p_value']:.4f}")

    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    capacity = ev.capacity_table(y_test, preds[best_name])
    print(f"\nreview capacity, using {best_name}")
    print(capacity.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\npermutation importance ...")
    importance = permutation_importance(
        gbm.best_estimator_, X_test, y_test, scoring="average_precision",
        n_repeats=3 if quick else 8, random_state=0, n_jobs=1,
    )
    order = np.argsort(-importance.importances_mean)
    for i in order[:10]:
        print(f"  {X_test.columns[i]:<24} {importance.importances_mean[i]:+.4f}")

    coefficients = logistic_odds_ratios(logistic.best_estimator_)
    coefficients.to_csv(REPORTS / "odds_ratios.csv", index=False)

    print("\nsplit-rule check ...")
    gbm_params = {k.replace("clf__", ""): v for k, v in gbm.best_params_.items()}
    leakage = leakage_experiment(cohort, gbm_params)
    for label, auc in leakage.items():
        print(f"  {label:<22} ROC-AUC {auc:.4f}")

    ev.plot_curves(preds, y_test)
    ev.plot_calibration(preds, y_test)
    ev.plot_importance(list(X_test.columns), importance.importances_mean)
    ev.plot_capacity(capacity)

    with open(REPORTS / "metrics.json", "w") as f:
        json.dump({
            "n_train": int(len(train)), "n_test": int(len(test)),
            "prevalence_test": float(y_test.mean()),
            "n_features": int(X_train.shape[1]),
            "best_params": {"logistic": logistic.best_params_, "gbm": gbm.best_params_},
            "cv_pr_auc": {"logistic": logistic.best_score_, "gbm": gbm.best_score_},
            "test": results,
            "comparisons": comparisons,
            "capacity": capacity.to_dict(orient="records"),
            "split_rule_check": leakage,
            "top_importance": {X_test.columns[i]: float(importance.importances_mean[i])
                               for i in order[:15]},
        }, f, indent=2)
    print(f"\ndone in {time.time() - started:.0f}s. figures in reports/figures/")


def logistic_odds_ratios(pipeline):
    names = pipeline.named_steps["prep"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coefs,
                          "odds_ratio": np.exp(coefs)})
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(**vars(parser.parse_args()))
