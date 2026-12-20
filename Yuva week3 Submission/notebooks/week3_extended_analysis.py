import pandas as pd, numpy as np, json, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    roc_curve,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    RepeatedStratifiedKFold,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from scipy.cluster.hierarchy import linkage, dendrogram

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "dataset" / "student_performance_week3.csv"
df = pd.read_csv(D)
R = {}
print(df.passed.value_counts(), df.describe().round(2))
# --- clustering
cf = ["study_hours_per_day", "attendance_pct", "final_score"]
X = StandardScaler().fit_transform(
    SimpleImputer(strategy="median").fit_transform(df[cf])
)
print(
    df[cf + ["passed"]]
    .assign(p=(df.passed == "Yes").astype(int))
    .drop(columns="passed")
    .corr()
    .round(2)
)
# k=2 vs 4 profiles
for k in (2, 4):
    l = KMeans(k, random_state=42, n_init=10).fit_predict(X)
    d = df.assign(c=l)
    prof = d.groupby("c")[cf].mean().round(2)
    prof["n"] = d.groupby("c").size()
    prof["pass_rate_%"] = (
        d.groupby("c").passed.apply(lambda s: (s == "Yes").mean()) * 100
    ).round(1)
    print("k=", k)
    print(prof)
    prof.to_csv(str(ROOT / "output" / "Clustering results" / f"profile_k{k}.csv"))
# stability of k across seeds
stab = []
for s in range(10):
    for k in range(2, 7):
        l = KMeans(k, random_state=s, n_init=10).fit_predict(X)
        stab.append((k, silhouette_score(X, l)))
st = (
    pd.DataFrame(stab, columns=["k", "sil"])
    .groupby("k")
    .sil.agg(["mean", "std"])
    .round(4)
)
print(st)
st.to_csv(str(ROOT / "output" / "Clustering results" / "kmeans_seed_stability.csv"))
# linkage comparison
rows = []
km2 = KMeans(2, random_state=42, n_init=10).fit_predict(X)
for lk in ["ward", "complete", "average", "single"]:
    for k in (2, 4):
        l = AgglomerativeClustering(n_clusters=k, linkage=lk).fit_predict(X)
        rows.append(
            dict(
                linkage=lk,
                k=k,
                silhouette=silhouette_score(X, l),
                davies_bouldin=davies_bouldin_score(X, l),
                sizes=sorted(np.bincount(l).tolist(), reverse=True),
            )
        )
for k in (2, 4):
    l = KMeans(k, random_state=42, n_init=10).fit_predict(X)
    rows.append(
        dict(
            linkage="K-Means",
            k=k,
            silhouette=silhouette_score(X, l),
            davies_bouldin=davies_bouldin_score(X, l),
            sizes=sorted(np.bincount(l).tolist(), reverse=True),
        )
    )
lk = pd.DataFrame(rows).round(3)
print(lk)
lk.to_csv(
    str(ROOT / "output" / "Clustering results" / "linkage_comparison.csv"), index=False
)
hw = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X)
ari = adjusted_rand_score(km2, hw)
print("ARI kmeans vs ward k=2", ari)
R["ari_km_ward"] = ari
# elbow
inertia = [KMeans(k, random_state=42, n_init=10).fit(X).inertia_ for k in range(1, 9)]
print(inertia)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(range(1, 9), inertia, "o-")
ax[0].set_xlabel("k")
ax[0].set_ylabel("Inertia")
ax[0].set_title("Elbow plot")
Z = linkage(X, "ward")
dendrogram(Z, truncate_mode="lastp", p=20, ax=ax[1], no_labels=True)
ax[1].set_title("Ward dendrogram (last 20 merges)")
ax[1].set_ylabel("Merge distance")
plt.tight_layout()
plt.savefig(str(ROOT / "images" / "elbow_dendrogram.png"), dpi=130)
plt.close()
# --- classification
num = ["age", "study_hours_per_day", "attendance_pct"]
cat = ["department", "learning_mode"]
Xc = df[num + cat]
y = (df.passed == "Yes").astype(int)
pre = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]
            ),
            num,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("i", SimpleImputer(strategy="most_frequent")),
                    ("o", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat,
        ),
    ]
)
Xtr, Xte, ytr, yte = train_test_split(Xc, y, test_size=0.2, random_state=42, stratify=y)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN (k=5)": KNeighborsClassifier(),
    "KNN tuned (k=9)": KNeighborsClassifier(n_neighbors=9),
    "Random Forest": RandomForestClassifier(random_state=42),
}
base = y.mean()
print("majority baseline acc", max(base, 1 - base))
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
res = []
fig, ax = plt.subplots(figsize=(6, 5))
fit = {}
for n, m in models.items():
    p = Pipeline([("pre", pre), ("m", m)])
    s = cross_val_score(p, Xtr, ytr, cv=rcv, scoring="f1")
    a = cross_val_score(p, Xtr, ytr, cv=rcv, scoring="roc_auc")
    p.fit(Xtr, ytr)
    pr = p.predict_proba(Xte)[:, 1]
    fpr, tpr, _ = roc_curve(yte, pr)
    ax.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(yte,pr):.2f})")
    fit[n] = p
    res.append(
        dict(
            model=n,
            f1_mean=s.mean(),
            f1_std=s.std(),
            auc_mean=a.mean(),
            auc_std=a.std(),
        )
    )
ax.plot([0, 1], [0, 1], "k--", label="Chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves on the held-out test set")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(str(ROOT / "images" / "roc_curves.png"), dpi=130)
plt.close()
rr = pd.DataFrame(res).round(4)
print(rr)
rr.to_csv(
    str(ROOT / "output" / "Classification results" / "repeated_cv_results.csv"),
    index=False,
)
# baseline dummy f1
print("always-Yes F1:", f1_score(yte, np.ones_like(yte)), "acc", (yte == 1).mean())
# coefficients + permutation importance
lr = fit["Logistic Regression"]
names = lr.named_steps["pre"].get_feature_names_out()
coef = pd.Series(lr.named_steps["m"].coef_[0], index=names).sort_values()
print(coef.round(3))
coef.round(3).to_csv(
    str(ROOT / "output" / "Additional analysis" / "logreg_coefficients.csv")
)
pi = permutation_importance(
    lr, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=42
)
pim = pd.Series(pi.importances_mean, index=num + cat).sort_values(ascending=False)
print("perm LR", pim.round(3))
rf = fit["Random Forest"]
pi2 = permutation_importance(
    rf, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=42
)
pim2 = pd.Series(pi2.importances_mean, index=num + cat).sort_values(ascending=False)
print("perm RF", pim2.round(3))
pd.DataFrame({"logreg": pim, "random_forest": pim2}).round(4).to_csv(
    str(ROOT / "output" / "Additional analysis" / "permutation_importance.csv")
)
fig, ax = plt.subplots(figsize=(6, 3.5))
w = 0.38
idx = np.arange(len(pim))
ax.barh(idx - w / 2, pim.values, w, label="Logistic Regression")
ax.barh(idx + w / 2, pim2[pim.index].values, w, label="Random Forest")
ax.set_yticks(idx)
ax.set_yticklabels(pim.index)
ax.invert_yaxis()
ax.set_xlabel("Drop in ROC-AUC when shuffled")
ax.legend()
ax.set_title("Permutation importance (test set)")
plt.tight_layout()
plt.savefig(str(ROOT / "images" / "permutation_importance.png"), dpi=130)
plt.close()
# threshold analysis for LR
pr = lr.predict_proba(Xte)[:, 1]
for t in (0.4, 0.5, 0.6, 0.7):
    pp = (pr >= t).astype(int)
    cm = confusion_matrix(yte, pp)
    print(t, cm.ravel(), round(f1_score(yte, pp), 3))
# relationship final score ~ features (why linear works)
print(
    df[["study_hours_per_day", "attendance_pct", "age", "final_score"]]
    .corr()
    .round(2)["final_score"]
)
print(
    df.groupby("department").passed.apply(lambda s: (s == "Yes").mean()).round(2),
    df.groupby("learning_mode").passed.apply(lambda s: (s == "Yes").mean()).round(2),
)

# ---------------------------------------------------------------------------
# Supporting numbers quoted in the Word report (saved so every figure can be traced to a file)
# ---------------------------------------------------------------------------
rows = []


def add(group, item, value):
    rows.append({"group": group, "item": item, "value": round(float(value), 4)})


num_cols = ["age", "study_hours_per_day", "attendance_pct"]
add("data", "rows", len(df))
add("data", "missing_cells_total", df.isna().sum().sum())
add("data", "rows_with_any_missing", df.isna().any(axis=1).sum())
add("data", "students_passed_Yes", (df.passed == "Yes").sum())
add("data", "students_passed_No", (df.passed == "No").sum())
for c in num_cols:
    add("data", f"{c}_mean", df[c].mean())
    add("data", f"{c}_median", df[c].median())
    add("data", f"{c}_skewness", df[c].skew())
add("data", "min_final_score_of_Yes", df.loc[df.passed == "Yes", "final_score"].min())
add("data", "max_final_score_of_No", df.loc[df.passed == "No", "final_score"].max())
for c in num_cols:
    add("data", f"corr_final_score_vs_{c}", df["final_score"].corr(df[c]))
add(
    "data",
    "corr_study_hours_vs_attendance",
    df["study_hours_per_day"].corr(df["attendance_pct"]),
)
for g, s in df.groupby("department").passed:
    add("data", f"pass_rate_{g}", (s == "Yes").mean())
    add("data", f"students_{g}", len(s))
for g, s in df.groupby("learning_mode").passed:
    add("data", f"pass_rate_{g}", (s == "Yes").mean())

for i, v in enumerate(inertia, start=1):
    add("clustering", f"kmeans_inertia_k{i}", v)
add("clustering", "adjusted_rand_index_kmeans_vs_ward_k2", ari)

add("classification", "test_students", len(yte))
add("classification", "baseline_always_Yes_test_accuracy", (yte == 1).mean())
add("classification", "baseline_always_Yes_test_f1", f1_score(yte, np.ones_like(yte)))
for n_, p_ in fit.items():
    add(
        "classification",
        f"test_roc_auc_{n_}",
        roc_auc_score(yte, p_.predict_proba(Xte)[:, 1]),
    )
for t in (0.4, 0.5, 0.6, 0.7):
    tn, fp, fn, tp = confusion_matrix(yte, (pr >= t).astype(int)).ravel()
    for k_, v_ in (
        ("TN_No_found", tn),
        ("FP_No_missed", fp),
        ("TP_Yes_found", tp),
        ("FN_Yes_missed", fn),
    ):
        add("classification", f"logreg_threshold_{t}_{k_}", v_)
    add(
        "classification",
        f"logreg_threshold_{t}_f1",
        f1_score(yte, (pr >= t).astype(int)),
    )
pd.DataFrame(rows).to_csv(
    str(ROOT / "output" / "Additional analysis" / "report_supporting_numbers.csv"),
    index=False,
)
