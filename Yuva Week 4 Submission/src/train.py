"""Week 4 - training script.

Trains two models on the student dataset:
  1. a regressor that predicts final_score
  2. a classifier that predicts passed (Yes/No)
Both are full scikit-learn pipelines (imputing, scaling, encoding + model),
so the saved file can take raw input and does not need any separate preprocessing.

Run from the project root:  python src/train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedKFold,
    RepeatedStratifiedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
NUM = ["age", "study_hours_per_day", "attendance_pct"]
CAT = ["department", "learning_mode"]


def make_preprocessor():
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT,
            ),
        ]
    )


def save_supporting_numbers(
    X, y_score, y_pass, X_tr, X_te, s_tr, s_te, p_tr, p_te, path
):
    """Saves the numbers quoted in the report (all metrics, train vs test, fewer inputs, baselines)."""

    rows = []

    def add(group, item, value):
        rows.append({"group": group, "item": item, "value": round(float(value), 6)})

    def pipe(model, num=NUM, cat=CAT):
        steps = [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num,
            )
        ]
        if cat:
            steps.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    cat,
                )
            )
        return Pipeline([("prep", ColumnTransformer(steps)), ("model", model)])

    two = ["study_hours_per_day", "attendance_pct"]
    cv_r = RepeatedKFold(
        n_splits=5, n_repeats=3, random_state=SEED
    )  # same as model selection
    cv_c = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=3, random_state=SEED
    )  # same as model selection

    # ----- regression -----
    add(
        "regression",
        "baseline_mean_test_mae",
        mean_absolute_error(s_te, np.full(len(s_te), s_tr.mean())),
    )
    add(
        "regression",
        "baseline_mean_test_rmse",
        np.sqrt(mean_squared_error(s_te, np.full(len(s_te), s_tr.mean()))),
    )
    add(
        "regression",
        "baseline_mean_test_r2",
        r2_score(s_te, np.full(len(s_te), s_tr.mean())),
    )
    add("regression", "score_std_all_rows", y_score.std())
    reg_models = {
        "Linear": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=SEED
        ),
    }
    for name, model in reg_models.items():
        cvr = cross_validate(
            pipe(model),
            X_tr,
            s_tr,
            cv=cv_r,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )
        add("regression", f"{name}_cv_mae", -cvr["test_mae"].mean())
        add("regression", f"{name}_cv_rmse", -cvr["test_rmse"].mean())
        add("regression", f"{name}_cv_r2", cvr["test_r2"].mean())
        fitted = pipe(model).fit(X_tr, s_tr)
        for tag, Xs, ys in (("train", X_tr, s_tr), ("test", X_te, s_te)):
            pr = fitted.predict(Xs)
            add("regression", f"{name}_{tag}_mae", mean_absolute_error(ys, pr))
            add("regression", f"{name}_{tag}_rmse", np.sqrt(mean_squared_error(ys, pr)))
            add("regression", f"{name}_{tag}_r2", r2_score(ys, pr))
    for tag, (model, num, cat) in {
        "Linear_study_hours_only": (LinearRegression(), ["study_hours_per_day"], []),
        "Linear_study_and_attendance": (LinearRegression(), two, []),
        "Linear_all_inputs": (LinearRegression(), NUM, CAT),
        "RandomForest_study_and_attendance": (
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=3, random_state=SEED
            ),
            two,
            [],
        ),
        "RandomForest_min_leaf_10": (
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=10, random_state=SEED
            ),
            NUM,
            CAT,
        ),
    }.items():
        add(
            "regression",
            f"cv_r2_{tag}",
            cross_val_score(
                pipe(model, num, cat), X_tr, s_tr, cv=cv_r, scoring="r2"
            ).mean(),
        )
        add(
            "regression",
            f"cv_rmse_{tag}",
            -cross_val_score(
                pipe(model, num, cat),
                X_tr,
                s_tr,
                cv=cv_r,
                scoring="neg_root_mean_squared_error",
            ).mean(),
        )
    lin_all = pipe(LinearRegression()).fit(X, y_score)  # same as the deployed regressor
    prep = lin_all.named_steps["prep"]
    idx = NUM.index("study_hours_per_day")
    add(
        "regression",
        "deployed_points_per_extra_study_hour",
        lin_all.named_steps["model"].coef_[idx]
        / prep.named_transformers_["num"].named_steps["scale"].scale_[idx],
    )

    # ----- classification -----
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc",
    }
    clf_models = {
        "LogReg": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(min_samples_leaf=3, random_state=SEED),
    }
    add("classification", "baseline_always_Yes_test_accuracy", (p_te == 1).mean())
    add(
        "classification",
        "baseline_always_Yes_test_f1",
        f1_score(p_te, np.ones(len(p_te), dtype=int)),
    )
    add("classification", "baseline_always_Yes_test_balanced_accuracy", 0.5)
    add("classification", "test_students_No", (p_te == 0).sum())
    add("classification", "test_students_Yes", (p_te == 1).sum())
    for name, model in clf_models.items():
        cvr = cross_validate(pipe(model), X_tr, p_tr, cv=cv_c, scoring=scoring)
        for k in scoring:
            add("classification", f"{name}_cv_{k}", cvr["test_" + k].mean())
        fitted = pipe(model).fit(X_tr, p_tr)
        for tag, Xs, ys in (("train", X_tr, p_tr), ("test", X_te, p_te)):
            pred = fitted.predict(Xs)
            prob = fitted.predict_proba(Xs)[:, 1]
            add("classification", f"{name}_{tag}_accuracy", accuracy_score(ys, pred))
            add("classification", f"{name}_{tag}_roc_auc", roc_auc_score(ys, prob))
            add(
                "classification",
                f"{name}_{tag}_balanced_accuracy",
                balanced_accuracy_score(ys, pred),
            )
        pred = fitted.predict(X_te)
        add("classification", f"{name}_test_precision_Yes", precision_score(p_te, pred))
        add("classification", f"{name}_test_recall_Yes", recall_score(p_te, pred))
        add("classification", f"{name}_test_f1_Yes", f1_score(p_te, pred))
        add(
            "classification",
            f"{name}_test_precision_No",
            precision_score(p_te, pred, pos_label=0),
        )
        add(
            "classification",
            f"{name}_test_recall_No",
            recall_score(p_te, pred, pos_label=0),
        )
        add(
            "classification",
            f"{name}_test_macro_f1",
            f1_score(p_te, pred, average="macro"),
        )
        tn, fp, fn, tp = confusion_matrix(p_te, pred).ravel()
        for k, v in (("TN", tn), ("FP", fp), ("FN", fn), ("TP", tp)):
            add("classification", f"{name}_test_confusion_{k}", v)
    for tag, (model, num, cat) in {
        "LogReg_study_hours_only": (
            LogisticRegression(max_iter=1000),
            ["study_hours_per_day"],
            [],
        ),
        "LogReg_study_and_attendance": (LogisticRegression(max_iter=1000), two, []),
        "LogReg_all_inputs": (LogisticRegression(max_iter=1000), NUM, CAT),
        "RandomForest_study_and_attendance": (
            RandomForestClassifier(min_samples_leaf=3, random_state=SEED),
            two,
            [],
        ),
        "RandomForest_max_depth_3": (
            RandomForestClassifier(max_depth=3, min_samples_leaf=3, random_state=SEED),
            NUM,
            CAT,
        ),
    }.items():
        add(
            "classification",
            f"cv_roc_auc_{tag}",
            cross_val_score(
                pipe(model, num, cat), X_tr, p_tr, cv=cv_c, scoring="roc_auc"
            ).mean(),
        )
        add(
            "classification",
            f"cv_balanced_accuracy_{tag}",
            cross_val_score(
                pipe(model, num, cat), X_tr, p_tr, cv=cv_c, scoring="balanced_accuracy"
            ).mean(),
        )
        add(
            "classification",
            f"cv_f1_{tag}",
            cross_val_score(
                pipe(model, num, cat), X_tr, p_tr, cv=cv_c, scoring="f1"
            ).mean(),
        )

    # ----- alternative: predict the score, then say "pass" when the predicted score is 65 or more -----
    f1s, bals = [], []
    for tr, te in cv_c.split(X_tr, p_tr):
        m = pipe(LinearRegression()).fit(X_tr.iloc[tr], s_tr.iloc[tr])
        pred = (m.predict(X_tr.iloc[te]) >= 65).astype(int)
        f1s.append(f1_score(p_tr.iloc[te], pred))
        bals.append(balanced_accuracy_score(p_tr.iloc[te], pred))
    add("alternative_score_then_threshold", "cv_f1", np.mean(f1s))
    add("alternative_score_then_threshold", "cv_balanced_accuracy", np.mean(bals))
    m = pipe(LinearRegression()).fit(X_tr, s_tr)
    pred = (m.predict(X_te) >= 65).astype(int)
    add("alternative_score_then_threshold", "test_accuracy", accuracy_score(p_te, pred))
    add(
        "alternative_score_then_threshold",
        "test_balanced_accuracy",
        balanced_accuracy_score(p_te, pred),
    )
    add("alternative_score_then_threshold", "test_f1", f1_score(p_te, pred))
    add(
        "alternative_score_then_threshold",
        "test_recall_No",
        recall_score(p_te, pred, pos_label=0),
    )

    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    df = pd.read_csv(ROOT / "data" / "student_performance.csv")
    X = df[NUM + CAT]
    y_score = df["final_score"]
    y_pass = (df["passed"] == "Yes").astype(int)

    # one split for both tasks, stratified on pass/fail
    X_tr, X_te, s_tr, s_te, p_tr, p_te = train_test_split(
        X, y_score, y_pass, test_size=0.2, random_state=SEED, stratify=y_pass
    )

    metrics = {"rows": len(df), "train_rows": len(X_tr), "test_rows": len(X_te)}

    # ---------- regression ----------
    reg_candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=SEED
        ),
    }
    cv_r = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    reg_rows = []
    for name, model in reg_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
        rmse = -cross_val_score(
            pipe, X_tr, s_tr, cv=cv_r, scoring="neg_root_mean_squared_error"
        )
        r2 = cross_val_score(pipe, X_tr, s_tr, cv=cv_r, scoring="r2")
        reg_rows.append(
            {
                "model": name,
                "cv_rmse": rmse.mean(),
                "cv_rmse_std": rmse.std(),
                "cv_r2": r2.mean(),
            }
        )
    reg_table = pd.DataFrame(reg_rows).round(3)
    best_reg_name = reg_table.sort_values("cv_rmse").iloc[0]["model"]
    reg_pipe = Pipeline(
        [("prep", make_preprocessor()), ("model", reg_candidates[best_reg_name])]
    )
    reg_pipe.fit(X_tr, s_tr)
    s_pred = reg_pipe.predict(X_te)
    metrics["regression"] = {
        "selected_model": best_reg_name,
        "test_mae": mean_absolute_error(s_te, s_pred),
        "test_rmse": float(np.sqrt(mean_squared_error(s_te, s_pred))),
        "test_r2": r2_score(s_te, s_pred),
    }

    # ---------- classification ----------
    clf_candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest Classifier": RandomForestClassifier(
            min_samples_leaf=3, random_state=SEED
        ),
    }
    cv_c = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    clf_rows = []
    for name, model in clf_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
        row = {"model": name}
        for key, scoring in [
            ("cv_f1", "f1"),
            ("cv_balanced_acc", "balanced_accuracy"),
            ("cv_roc_auc", "roc_auc"),
        ]:
            row[key] = cross_val_score(
                pipe, X_tr, p_tr, cv=cv_c, scoring=scoring
            ).mean()
        clf_rows.append(row)
    clf_table = pd.DataFrame(clf_rows).round(3)
    # pick on balanced accuracy + AUC average, because plain F1 rewards predicting "Yes" for everyone
    clf_table["selection_score"] = (
        clf_table["cv_balanced_acc"] + clf_table["cv_roc_auc"]
    ) / 2
    best_clf_name = clf_table.sort_values("selection_score", ascending=False).iloc[0][
        "model"
    ]
    clf_pipe = Pipeline(
        [("prep", make_preprocessor()), ("model", clf_candidates[best_clf_name])]
    )
    clf_pipe.fit(X_tr, p_tr)
    p_pred = clf_pipe.predict(X_te)
    p_prob = clf_pipe.predict_proba(X_te)[:, 1]
    cm = confusion_matrix(p_te, p_pred)
    metrics["classification"] = {
        "selected_model": best_clf_name,
        "test_accuracy": accuracy_score(p_te, p_pred),
        "test_balanced_accuracy": balanced_accuracy_score(p_te, p_pred),
        "test_precision": precision_score(p_te, p_pred),
        "test_recall": recall_score(p_te, p_pred),
        "test_f1": f1_score(p_te, p_pred),
        "test_roc_auc": roc_auc_score(p_te, p_prob),
        "majority_class_accuracy": max(p_te.mean(), 1 - p_te.mean()),
        "confusion_matrix": cm.tolist(),
    }

    # ---------- save tables, models, plots ----------
    out = ROOT / "outputs"
    img = ROOT / "images"
    mod = ROOT / "models"
    reg_table.to_csv(out / "regression_model_selection.csv", index=False)
    clf_table.to_csv(out / "classification_model_selection.csv", index=False)

    # final models are refitted on ALL rows before saving (the test score above came from the split)
    reg_final = Pipeline(
        [("prep", make_preprocessor()), ("model", reg_candidates[best_reg_name])]
    ).fit(X, y_score)
    clf_final = Pipeline(
        [("prep", make_preprocessor()), ("model", clf_candidates[best_clf_name])]
    ).fit(X, y_pass)
    joblib.dump(reg_final, mod / "score_regressor.joblib")
    joblib.dump(clf_final, mod / "pass_classifier.joblib")

    meta = {
        "features": NUM + CAT,
        "numeric_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUM},
        "departments": sorted(df["department"].dropna().unique().tolist()),
        "learning_modes": sorted(df["learning_mode"].dropna().unique().tolist()),
        "pass_mark": 65,
        "regressor": best_reg_name,
        "classifier": best_clf_name,
        "sklearn_version": sklearn.__version__,
    }
    (mod / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    plt.figure(figsize=(5, 5))
    plt.scatter(s_te, s_pred, alpha=0.7)
    lim = [min(s_te.min(), s_pred.min()) - 2, max(s_te.max(), s_pred.max()) + 2]
    plt.plot(lim, lim, "k--", label="Perfect prediction")
    plt.xlabel("Actual final score")
    plt.ylabel("Predicted final score")
    plt.title(f"{best_reg_name}: predicted vs actual (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(img / "predicted_vs_actual.png", dpi=130)
    plt.close()

    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    plt.xticks([0, 1], ["No", "Yes"])
    plt.yticks([0, 1], ["No", "Yes"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{best_clf_name}\nconfusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(img / "confusion_matrix.png", dpi=130)
    plt.close()

    # which inputs drive the score model (only meaningful for linear model)
    if best_reg_name == "Linear Regression":
        names = reg_final.named_steps["prep"].get_feature_names_out()
        coefs = pd.Series(
            reg_final.named_steps["model"].coef_, index=names
        ).sort_values()
        coefs.round(3).to_csv(out / "regression_coefficients.csv")
        plt.figure(figsize=(6, 4))
        coefs.plot.barh()
        plt.xlabel("Change in predicted score (per 1 SD / per category)")
        plt.title("What moves the predicted score")
        plt.tight_layout()
        plt.savefig(img / "regression_coefficients.png", dpi=130)
        plt.close()

    # ---------- extra numbers used in the report (does not change the models or the results above) ----------
    save_supporting_numbers(
        X,
        y_score,
        y_pass,
        X_tr,
        X_te,
        s_tr,
        s_te,
        p_tr,
        p_te,
        out / "supporting_numbers.csv",
    )

    print(reg_table.to_string(index=False))
    print(clf_table.to_string(index=False))
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
