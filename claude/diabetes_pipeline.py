"""diabetes_pipeline.py

Random Forest and XGBoost on the MLNN diabetes workbook.

Run from the folder that holds this script:
    python diabetes_pipeline.py

Reads  ../data/MLNN_assignment_data_2026A.xlsx   (one folder up, inside data)
Writes plots/*.png (Greys, 300 dpi) and results_summary.json beside this script.
Settings left unset (None) are left out of the fitted settings in the JSON.
"""
import json
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, recall_score, precision_score,
                             f1_score, accuracy_score, matthews_corrcoef, average_precision_score,
                             log_loss, confusion_matrix)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
SEED = 727
TRAIN_SHARES = {"split_76": 0.76, "split_66": 0.66}
CURVE_FRAC = 0.20            # share of the training overlap held back as the curve set
CURVE_ROUNDS = 50            # curves run from 1 to 50
CURVE_EPS = 1e-6             # probability clip used only for curve log loss

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
PLOTS = HERE / "plots"
SUMMARY_PATH = HERE / "results_summary.json"

FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "pedigree", "age"]
ZERO_AS_BLANK = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
AGE_MIN, AGE_MAX = 18, 100
FLAG_NAMES = [f + "_isna" for f in FEATURES]
ALL_NAMES = FEATURES + FLAG_NAMES
N = len(FEATURES)

PRETTY = {"pregnancies": "Pregnancies", "glucose": "Glucose (mg/dL)", "blood_pressure": "Blood pressure (mmHg)",
          "skin_thickness": "Skin thickness (mm)", "insulin": "Insulin (mu U/ml)", "bmi": "BMI (kg/m2)",
          "pedigree": "Pedigree function", "age": "Age (years)", "outcome": "Outcome"}

AGE_BINS = [AGE_MIN, 30, 40, 50, AGE_MAX + 1]
AGE_GROUPS = ["18-29", "30-39", "40-49", "50+"]
BAD_AGE = "Missing / Out-of-range"
AGE_BUCKETS = AGE_GROUPS + [BAD_AGE]
GLUCOSE_BINS = [0, 100, 126, 150, np.inf]
GLUCOSE_BANDS = ["<100", "100-125", "126-149", "150+"]

SCORE_ORDER = ["recall", "f1", "roc_auc", "balanced_accuracy", "specificity",
               "precision", "accuracy", "mcc", "pr_auc", "log_loss"]

DARK = "#222222"
MID = "#777777"
GREYS = plt.cm.Greys
plt.rcParams.update({"savefig.dpi": 300, "figure.dpi": 100, "font.size": 10,
                     "axes.titlesize": 11, "axes.labelsize": 10,
                     "axes.edgecolor": DARK, "axes.labelcolor": DARK,
                     "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK})


def rel(path):
    return Path(os.path.relpath(path, HERE)).as_posix()


def save(fig, name):
    PLOTS.mkdir(exist_ok=True)
    out = PLOTS / name
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.35, facecolor="white")
    plt.close(fig)
    print("saved", rel(out))


# ----------------------------------------------------------------------------
# 1. Load, count repairs, drop exact repeats
# ----------------------------------------------------------------------------
raw = pd.read_excel(DATA_PATH, header=1, dtype=object)
raw.columns = FEATURES + ["outcome"]
raw["excel_row"] = np.arange(len(raw)) + 3          # row 1 blank, row 2 header, data from row 3
assert raw[FEATURES + ["outcome"]].notna().any(axis=1).all(), "unexpected blank row"
print("raw rows:", len(raw), "| data path:", rel(DATA_PATH))

key = raw[FEATURES + ["outcome"]].apply(lambda r: "|".join(repr(v) for v in r), axis=1)  # repr keeps 1 and "1" apart
dupes = raw.loc[key.duplicated(keep="first"), "excel_row"].tolist()
raw = raw.loc[~key.duplicated(keep="first")].reset_index(drop=True)
print("exact repeats dropped (Excel rows):", dupes, "| rows kept:", len(raw))
assert len(raw) == 768

MARKERS = {"?", "missing", "null", "n/a", "none", "", "-999", "nan"}
tally = {"text_recovered": 0, "marker_cells": 0}


def to_number(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return np.nan if v == -999 else float(v)
    s = str(v).strip().strip('"').strip("'").strip().lower()
    if s in MARKERS:
        tally["marker_cells"] += 1
        return np.nan
    tally["text_recovered"] += 1
    if s == "zero":
        return 0.0
    m = re.search(r"-?\d+(?:[.,]\d+)?", s)
    return float(m.group().replace(",", ".")) if m else np.nan


NEG = {"0", "false", "negative", "neg", "no"}
POS = {"1", "true", "yes", "pos", "positive"}


def to_label(v):
    s = str(v).strip().strip("'").strip('"').strip().lower()
    return 0 if s in NEG else 1 if s in POS else np.nan


X_all = raw[FEATURES].apply(lambda c: c.map(to_number)).astype(float)
y_series = raw["outcome"].map(to_label)
assert y_series.notna().all(), "unmapped outcome values"
y_all = y_series.astype(int).to_numpy()
X_np = X_all.to_numpy()
neg_n, pos_n = int((y_all == 0).sum()), int((y_all == 1).sum())
majority_share = max(neg_n, pos_n) / len(y_all)
print("tally:", tally, "| negative/positive:", neg_n, pos_n, "| majority share:", f"{majority_share:.1%}")

# ----------------------------------------------------------------------------
# 2. Two stratified outer splits, one curve set from their overlap
# ----------------------------------------------------------------------------
idx = np.arange(len(X_all))
outer = {}
for name, share in TRAIN_SHARES.items():
    tr, te = train_test_split(idx, train_size=share, stratify=y_all, random_state=SEED)
    outer[name] = {"train": np.sort(tr), "test": np.sort(te)}

overlap = np.intersect1d(outer["split_76"]["train"], outer["split_66"]["train"])
_, curve_idx = train_test_split(overlap, test_size=CURVE_FRAC, stratify=y_all[overlap], random_state=SEED)
curve_idx = np.sort(curve_idx)
for name in outer:
    outer[name]["train"] = np.setdiff1d(outer[name]["train"], curve_idx)

for name, d in outer.items():          # the curve set stays away from tests and from every search
    assert not set(curve_idx) & set(d["test"])
    assert not set(curve_idx) & set(d["train"])
    assert not set(d["train"]) & set(d["test"])
print("training overlap:", len(overlap), "| curve set:", len(curve_idx))
for name, d in outer.items():
    print(name, "fit rows:", len(d["train"]), "| test rows:", len(d["test"]))


def role_of(row_index, split):
    d = outer[split]
    if row_index in set(d["test"]):
        return "outer test"
    if row_index in set(curve_idx):
        return "curve set"
    return "fit portion"


excel_notes = []
for xl_row in (15, 91):
    hit = raw.index[raw["excel_row"] == xl_row]
    if len(hit) == 0:
        continue
    i = int(hit[0])
    excel_notes.append({"excel_row": xl_row, "raw_age": raw.loc[i, "age"], "raw_outcome": raw.loc[i, "outcome"],
                        "age_after_repair": float(X_all.loc[i, "age"]), "outcome_label": int(y_all[i]),
                        "role_by_split": {s: role_of(i, s) for s in outer}})
    print("Excel row", xl_row, "->", excel_notes[-1])


# ----------------------------------------------------------------------------
# 3. In-pipeline preprocessing
# ----------------------------------------------------------------------------
def mask_features(X):
    """Clinical zeros and ages outside 18 to 100 become blank."""
    D = pd.DataFrame(np.asarray(X, dtype=float), columns=FEATURES)
    for c in ZERO_AS_BLANK:
        D.loc[D[c] == 0, c] = np.nan
    D.loc[(D["age"] < AGE_MIN) | (D["age"] > AGE_MAX), "age"] = np.nan
    return D


class MaskAndFlag(BaseEstimator, TransformerMixin):
    """Mask, then append one isna() flag per feature (fixed columns, every row)."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        D = mask_features(X)
        return np.hstack([D.to_numpy(), D.isna().to_numpy(dtype=float)])


def make_prep():
    fill = ColumnTransformer(
        [("impute", IterativeImputer(estimator=BayesianRidge(), random_state=SEED), list(range(N))),
         ("flags", "passthrough", list(range(N, 2 * N)))], remainder="drop")
    return Pipeline([("mask_flag", MaskAndFlag()), ("fill", fill), ("scale", MinMaxScaler())])


def make_pipe(model):
    return Pipeline([("prep", make_prep()), ("model", model)])


# ----------------------------------------------------------------------------
# 4. Models: defaults and GridSearchCV (uniform weights, single thread)
# ----------------------------------------------------------------------------
def rf():
    return RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight=None)


def xgb():
    return XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss", scale_pos_weight=1)


RF_GRID = {"model__n_estimators": [200, 400], "model__max_depth": [4, 8, None],
           "model__min_samples_leaf": [1, 3, 5], "model__max_features": ["sqrt", 0.5]}
XGB_GRID = {"model__n_estimators": [100, 300], "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.1], "model__subsample": [0.8, 1.0]}
MODELS = {"RF": (rf, RF_GRID), "XGB": (xgb, XGB_GRID)}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fits = {}
for sname, d in outer.items():
    Xtr, ytr = X_np[d["train"]], y_all[d["train"]]
    for mname, (model_fn, grid) in MODELS.items():
        fits[(sname, mname, "default")] = {"estimator": make_pipe(model_fn()).fit(Xtr, ytr), "search": None}
        gs = GridSearchCV(make_pipe(model_fn()), grid, cv=cv, n_jobs=1, refit="roc_auc",
                          scoring={"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"}).fit(Xtr, ytr)
        b = gs.best_index_
        fits[(sname, mname, "tuned")] = {
            "estimator": gs.best_estimator_,
            "search": {"best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                       "cv_roc_auc": float(gs.cv_results_["mean_test_roc_auc"][b]),
                       "cv_balanced_accuracy": float(gs.cv_results_["mean_test_balanced_accuracy"][b])}}
        print(sname, mname, "fitted | best:", fits[(sname, mname, "tuned")]["search"]["best_params"])


def fid(key):
    return "_".join(key)


def panel_title(key):
    return f"{int(TRAIN_SHARES[key[0]] * 100)}% train, {key[1]} {key[2]}"


# ----------------------------------------------------------------------------
# 5. Outer-test scores, confusion counts, importance, age tables
# ----------------------------------------------------------------------------
def age_bucket(age_masked):
    cut = pd.cut(pd.Series(age_masked), bins=AGE_BINS, labels=AGE_GROUPS, right=False).astype(object)
    return np.where(pd.isna(cut), BAD_AGE, cut)


def age_tables(age_masked, y_true, pred):
    bucket = age_bucket(age_masked)
    missed, alarms = [], []
    for b in AGE_BUCKETS:
        m = bucket == b
        pos, neg = int(((y_true == 1) & m).sum()), int(((y_true == 0) & m).sum())
        fn, fp = int(((y_true == 1) & (pred == 0) & m).sum()), int(((y_true == 0) & (pred == 1) & m).sum())
        missed.append({"age_bucket": b, "positives": pos, "missed": fn, "missed_rate": fn / pos if pos else None})
        alarms.append({"age_bucket": b, "negatives": neg, "false_alarms": fp, "false_alarm_rate": fp / neg if neg else None})
    return {"missed_diabetics_by_age": missed, "false_alarms_by_age": alarms}


def score_all(y_true, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    s = {"recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
         "roc_auc": roc_auc_score(y_true, p), "balanced_accuracy": balanced_accuracy_score(y_true, pred),
         "specificity": tn / (tn + fp), "precision": precision_score(y_true, pred, zero_division=0),
         "accuracy": accuracy_score(y_true, pred), "mcc": matthews_corrcoef(y_true, pred),
         "pr_auc": average_precision_score(y_true, p), "log_loss": log_loss(y_true, p, labels=[0, 1])}
    return {k: s[k] for k in SCORE_ORDER}, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}, pred


def booster_config(model):
    if not isinstance(model, XGBClassifier):
        return None
    cfg = json.loads(model.get_booster().save_config())["learner"]
    cfg["gradient_booster"].pop("dart_train_param", None)
    return cfg


results, confusion, importance_by_fit, age_by_fit = {}, {}, {}, {}
for key, f in fits.items():
    sname = key[0]
    te = outer[sname]["test"]
    Xte, yte = X_np[te], y_all[te]
    pipe = f["estimator"]
    model = pipe.named_steps["model"]
    p = pipe.predict_proba(Xte)[:, 1]
    scores, conf, pred = score_all(yte, p)
    imp = model.feature_importances_
    order = np.argsort(-imp)
    importance = {ALL_NAMES[i]: float(imp[i]) for i in order}
    ages = age_tables(mask_features(Xte)["age"].to_numpy(), yte, pred)
    confusion[key], importance_by_fit[key], age_by_fit[key] = conf, importance, ages
    results[fid(key)] = {"scores": scores, "confusion": conf, "fitted_settings": {k: v for k, v in model.get_params().items() if v is not None},
                         "search": f["search"], "booster_config": booster_config(model),
                         "importance": importance, "age_tables": ages}

# ----------------------------------------------------------------------------
# 6. Curves on the curve set: log loss for 1 to 50 trees or boosting rounds
# ----------------------------------------------------------------------------
Xc, yc = X_np[curve_idx], y_all[curve_idx]
curves = {}
for key, f in fits.items():
    pipe = f["estimator"]
    Z = pipe[:-1].transform(Xc)
    model = pipe.named_steps["model"]
    if key[1] == "RF":
        per_tree = np.array([t.predict_proba(Z)[:, 1] for t in model.estimators_])
        k_max = min(CURVE_ROUNDS, len(per_tree))
        probs = [per_tree[:k].mean(axis=0) for k in range(1, k_max + 1)]
    else:
        k_max = min(CURVE_ROUNDS, model.get_booster().num_boosted_rounds())
        probs = [model.predict_proba(Z, iteration_range=(0, k))[:, 1] for k in range(1, k_max + 1)]
    curves[key] = (np.arange(1, k_max + 1),
                   np.array([log_loss(yc, np.clip(q, CURVE_EPS, 1 - CURVE_EPS), labels=[0, 1]) for q in probs]))

# ----------------------------------------------------------------------------
# 7. Pictures (Greys, 300 dpi)
# ----------------------------------------------------------------------------
masked_all = mask_features(X_np)
masked_all["outcome"] = y_all


def style_axes(ax, axis="both"):
    ax.grid(True, axis=axis, color="#cfcfcf", linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# 7a. Patients bars with the majority guide
fig, ax = plt.subplots(figsize=(8, 3.6))
shares = [neg_n / len(y_all) * 100, pos_n / len(y_all) * 100]
bars = ax.barh(["Negative (0)", "Positive (1)"], shares, color=[GREYS(0.35), GREYS(0.75)],
               edgecolor=DARK, height=0.55)
for bar, n, sh in zip(bars, [neg_n, pos_n], shares):
    ax.text(sh + 1.5, bar.get_y() + bar.get_height() / 2, f"{n} patients ({sh:.1f}%)", va="center", fontsize=10)
ax.axvline(majority_share * 100, color=DARK, linestyle="--", linewidth=1.4,
           label=f"{majority_share:.1%} majority guide")
ax.set_xlim(0, 112)
ax.set_ylim(-0.7, 1.7)
ax.set_xlabel(f"Patients (% of {len(y_all)})")
ax.set_ylabel("Outcome")
ax.set_title("Patients by outcome")
ax.legend(loc="lower right", frameon=False)
style_axes(ax, "x")
save(fig, "patients_bars.png")

# 7b. Boxes by outcome, #222222 medians, grid
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for ax, feat in zip(axes.ravel(), FEATURES):
    groups = [masked_all.loc[masked_all["outcome"] == k, feat].dropna().to_numpy() for k in (0, 1)]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.55,
                    medianprops={"color": DARK, "linewidth": 2.4},
                    boxprops={"edgecolor": DARK}, whiskerprops={"color": DARK}, capprops={"color": DARK},
                    flierprops={"marker": "o", "markersize": 3, "markerfacecolor": MID, "markeredgecolor": MID})
    for patch, shade in zip(bp["boxes"], (0.25, 0.55)):
        patch.set_facecolor(GREYS(shade))
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_title(PRETTY[feat])
    ax.margins(y=0.08)
    style_axes(ax, "y")
fig.suptitle("Masked features by outcome (blanks left out, medians in #222222)", y=1.0)
fig.tight_layout(pad=1.6)
save(fig, "boxplots_by_outcome.png")

# 7c. Masked Pearson, lower half
cols = FEATURES + ["outcome"]
corr = masked_all[cols].corr(method="pearson").to_numpy()
hide = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(np.ma.array(corr, mask=hide), cmap="Greys", vmin=-1, vmax=1)
for i in range(len(cols)):
    for j in range(i + 1):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if corr[i, j] > 0.45 else DARK)
ax.set_xticks(range(len(cols)))
ax.set_yticks(range(len(cols)))
ax.set_xticklabels([PRETTY[c] for c in cols], rotation=40, ha="right")
ax.set_yticklabels([PRETTY[c] for c in cols])
ax.set_title("Pearson correlation on masked values (lower half)")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
cb.set_label("Pearson r")
save(fig, "pearson_lower_masked.png")

# 7d. Glucose bands grouped by age
band_df = pd.DataFrame({"age": masked_all["age"], "glucose": masked_all["glucose"], "outcome": y_all})
band_df["age_group"] = pd.cut(band_df["age"], bins=AGE_BINS, labels=AGE_GROUPS, right=False)
band_df["band"] = pd.cut(band_df["glucose"], bins=GLUCOSE_BINS, labels=GLUCOSE_BANDS, right=False)
fig, ax = plt.subplots(figsize=(11, 5.4))
width = 0.19
for b_i, band in enumerate(GLUCOSE_BANDS):
    for g_i, grp in enumerate(AGE_GROUPS):
        cell = band_df[(band_df["age_group"] == grp) & (band_df["band"] == band)]
        if len(cell) == 0:
            continue
        x = g_i + (b_i - 1.5) * width
        rate = cell["outcome"].mean() * 100
        ax.bar(x, rate, width * 0.92, color=GREYS(0.22 + 0.2 * b_i), edgecolor=DARK, linewidth=0.8,
               label=f"{band} mg/dL" if g_i == 0 else None)
        ax.text(x, rate + 1.8, f"n={len(cell)}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(range(len(AGE_GROUPS)))
ax.set_xticklabels(AGE_GROUPS)
ax.set_ylim(0, 112)
ax.set_xlim(-0.6, len(AGE_GROUPS) - 0.4)
ax.set_xlabel("Age group (years, masked ages only)")
ax.set_ylabel("Positive patients (%)")
ax.set_title("Positive rate by glucose band within age groups (zero glucose left out)")
ax.legend(title="Glucose band", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
style_axes(ax, "y")
save(fig, "glucose_bands_by_age.png")

# 7e. Eight Actual and Predicted matrices: one combined picture, then one file per fit
vmax = max(max(c.values()) for c in confusion.values())


def draw_confusion(ax, key):
    c = confusion[key]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    ax.imshow(cm, cmap="Greys", vmin=0, vmax=vmax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=15,
                    color="white" if cm[i, j] > vmax * 0.5 else DARK)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(panel_title(key))


fig, axes = plt.subplots(2, 4, figsize=(15, 8))
for ax, key in zip(axes.ravel(), fits):
    draw_confusion(ax, key)
fig.suptitle("Outer test confusion matrices", y=1.0)
fig.tight_layout(pad=1.8, h_pad=3.5, w_pad=2.5)
save(fig, "confusion_matrices.png")

for key in fits:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    draw_confusion(ax, key)
    fig.tight_layout(pad=1.6)
    save(fig, f"confusion_{fid(key)}.png")

# 7f. Importance by name, per fit
fig, axes = plt.subplots(2, 4, figsize=(18, 11))
for ax, key in zip(axes.ravel(), fits):
    names = list(importance_by_fit[key])[::-1]
    vals = [importance_by_fit[key][n] for n in names]
    ax.barh(names, vals, color=GREYS(0.7), edgecolor=DARK, linewidth=0.6)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Importance")
    ax.set_title(panel_title(key))
    style_axes(ax, "x")
fig.suptitle("Feature importance by name (flags end in _isna)", y=1.0)
fig.tight_layout(pad=1.8)
save(fig, "importance_by_fit.png")

# 7g. Masked age errors
ymax = max(max(r["missed"] for r in age_by_fit[k]["missed_diabetics_by_age"]) for k in fits)
ymax = max(ymax, max(max(r["false_alarms"] for r in age_by_fit[k]["false_alarms_by_age"]) for k in fits))
fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharey=True)
xs = np.arange(len(AGE_BUCKETS))
for ax, key in zip(axes.ravel(), fits):
    miss = [r["missed"] for r in age_by_fit[key]["missed_diabetics_by_age"]]
    alarm = [r["false_alarms"] for r in age_by_fit[key]["false_alarms_by_age"]]
    ax.bar(xs - 0.2, miss, 0.38, color=GREYS(0.85), edgecolor=DARK, label="Missed diabetics")
    ax.bar(xs + 0.2, alarm, 0.38, color=GREYS(0.35), edgecolor=DARK, label="False alarms")
    for x, m, a in zip(xs, miss, alarm):
        ax.text(x - 0.2, m + ymax * 0.02, str(m), ha="center", va="bottom", fontsize=8)
        ax.text(x + 0.2, a + ymax * 0.02, str(a), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([b.replace(" / ", " /\n") for b in AGE_BUCKETS], fontsize=8)
    ax.set_ylim(0, ymax * 1.2)
    ax.set_xlim(-0.7, len(AGE_BUCKETS) - 0.3)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(panel_title(key))
    if ax in axes[:, 0]:
        ax.set_ylabel("Patients")
    style_axes(ax, "y")
handles, labels = axes.ravel()[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Outer test errors by masked age group", y=1.0)
fig.tight_layout(pad=1.8, rect=(0, 0.03, 1, 1))
save(fig, "age_errors_masked.png")

# 7h. Curve log loss, 1 to 50
ticks = [1, 10, 20, 30, 40, 50]
line_style = {("split_76", "default"): (DARK, "--"), ("split_76", "tuned"): (DARK, "-"),
              ("split_66", "default"): (MID, "--"), ("split_66", "tuned"): (MID, "-")}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
for ax, (mname, xlabel) in zip(axes, [("RF", "Trees"), ("XGB", "Boosting rounds")]):
    for key in fits:
        if key[1] != mname:
            continue
        x, y = curves[key]
        colour, ls = line_style[(key[0], key[2])]
        ax.plot(x, y, color=colour, linestyle=ls, linewidth=1.9,
                label=f"{int(TRAIN_SHARES[key[0]] * 100)}% train, {key[2]}")
        ax.plot(x[-1], y[-1], "o", color=colour, markersize=5)
    ax.set_xticks(ticks)
    ax.set_xlim(-1.5, CURVE_ROUNDS + 3)
    ax.margins(y=0.12)
    if mname == "RF":                       # one tree gives hard 0 or 1 votes, so the start is very high
        ax.set_yscale("log")
        ax.set_yticks([0.4, 0.5, 0.6, 0.8, 1, 2, 4])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("Log loss on the curve set (log scale)")
    else:
        ax.set_ylabel("Log loss on the curve set")
    ax.set_xlabel(xlabel)
    ax.set_title({"RF": "Random Forest", "XGB": "XGBoost"}[mname])
    style_axes(ax)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(pad=1.8, rect=(0, 0.04, 1, 1))
save(fig, "curve_log_loss.png")


# ----------------------------------------------------------------------------
# 8. results_summary.json (Recall and F1 lead the scores)
# ----------------------------------------------------------------------------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


summary = {
    "score_order": SCORE_ORDER,
    "seed": SEED,
    "rows_after_exact_repeats_removed": int(len(X_all)),
    "exact_repeat_excel_rows_dropped": dupes,
    "class_counts": {"negative": neg_n, "positive": pos_n},
    "majority_share": majority_share,
    "cleaning_tally": tally,
    "missing_value_markers": ("a question mark, the words missing, null, N/A and None, empty text, and the numeric "
                              "code minus nine hundred ninety nine; all become blank cells before the pipeline runs"),
    "excel_row_notes": excel_notes,
    "age_bucket_for_blank_or_invalid": BAD_AGE,
    "splits": {n: {"train_share": TRAIN_SHARES[n], "fit_rows": int(len(d["train"])), "test_rows": int(len(d["test"]))}
               for n, d in outer.items()},
    "training_overlap_rows": int(len(overlap)),
    "curve_set_rows": int(len(curve_idx)),
    "results": results,
}
with open(SUMMARY_PATH, "w") as fh:
    json.dump(clean(summary), fh, indent=2, allow_nan=False)
print("saved", rel(SUMMARY_PATH))

print()
print("Outer test scores (Recall and F1 first):")
table = pd.DataFrame({k: v["scores"] for k, v in results.items()}).T
print(table.round(3).to_string())