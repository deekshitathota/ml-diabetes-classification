from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn import metrics as m
from sklearn.experimental import enable_iterative_imputer
from sklearn.linear_model import BayesianRidge
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
BOOK = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"

PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

SEED = 727

NAMES = [
    "Pregnancies",
    "Glucose",
    "Blood pressure",
    "Skin thickness",
    "Insulin",
    "BMI",
    "Diabetes pedigree",
    "Age"
]

FEATURES = NAMES + [s + " missing" for s in NAMES]

BANDS = [
    "18-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70-100",
    "Missing / Out-of-range"
]

TICKS = [1, 10, 20, 30, 40, 50]

MEDIAN = dict(
    color="#222222",
    linewidth=2.5
)

GREY = plt.get_cmap("Greys")


def mask(x):
    def number(v):
        s = str(v).strip().lower().strip('"').replace(",", ".")

        if s in {
            "",
            "nan",
            "?",
            "n/a",
            "missing",
            "none",
            "null",
            "-999"
        }:
            return np.nan

        for unit in (" mg/dl", " mmhg", " kg/m2"):
            s = s.removesuffix(unit)

        return 0.0 if s == "zero" else float(s)

    a = x.apply(
        lambda col: col.map(number)
    ).replace(-999, np.nan)

    # Mask zero values in the five medical measurements.
    a[NAMES[1:6]] = a[NAMES[1:6]].replace(0, np.nan)

    # Retain ages from 18 through 100 inclusive.
    a["Age"] = a.Age.where(a.Age.between(18, 100))

    return a


def flags(a):
    # Capture missingness before filling.
    return a.isna().to_numpy(dtype=float)


def values_first(a):
    # Place measurements before their missingness indicators.
    return np.roll(a, 8, axis=1)


def pipeline(model):
    return Pipeline([
        (
            "mask",
            FunctionTransformer(mask)
        ),
        (
            "inputs",
            FeatureUnion([
                (
                    "flags",
                    FunctionTransformer(flags)
                ),
                (
                    "values",
                    IterativeImputer(
                        estimator=BayesianRidge(),
                        random_state=SEED,
                        keep_empty_features=True
                    )
                )
            ])
        ),
        (
            "order",
            FunctionTransformer(values_first)
        ),
        (
            "scale",
            MinMaxScaler()
        ),
        (
            "model",
            model
        )
    ])


def save(fig, name):
    fig.savefig(
        PLOTS / (name + ".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=.18,
        facecolor="white"
    )

    plt.close(fig)


def glucose_plot(a, y, bands):
    labels = [
        "<100",
        "100-124",
        "125-149",
        "150+",
        "Missing"
    ]

    glucose = pd.cut(
        a.Glucose,
        [-np.inf, 100, 125, 150, np.inf],
        right=False,
        labels=labels[:-1]
    ).astype(object).fillna(labels[-1])

    fig, ax = plt.subplots(
        figsize=(13, 5),
        layout="constrained"
    )

    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".87")

    table = {b: {} for b in BANDS}

    for j, label in enumerate(labels):
        for i, b in enumerate(BANDS):
            group = y[
                (bands == b) &
                (glucose == label)
            ]

            n = len(group)
            pos = int(group.sum())

            rate = pos / n if n else None

            table[b][label] = dict(
                n=n,
                positives=pos,
                rate=rate
            )

            x = i + (j - 2) * .17

            if n:
                ax.bar(
                    x,
                    rate,
                    width=.15,
                    color=GREY(.18 + .17 * j),
                    edgecolor=".18",
                    linewidth=.7
                )

                ax.text(
                    x,
                    rate + .025,
                    str(n),
                    ha="center",
                    fontsize=8
                )

    handles = [
        matplotlib.patches.Patch(
            facecolor=GREY(.18 + .17 * j),
            edgecolor=".18",
            label=s
        )
        for j, s in enumerate(labels)
    ]

    ax.legend(
        handles=handles,
        title="Glucose (mg/dL)",
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(.5, 1.01),
        frameon=False
    )

    ax.set(
        xticks=range(7),
        xticklabels=BANDS,
        ylim=(0, 1.12),
        xlim=(-.55, 6.55),
        ylabel="Positive outcome rate",
        xlabel=(
            "Age in years. Numbers show group size. "
            "Blank positions have no patients."
        )
    )

    ax.yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(1)
    )

    save(fig, "glucose_by_age")

    return table


def describe(a, y):
    # Outcome distribution and majority class baseline.

    counts = y.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 2.8))

    ax.barh(
        ["Negative", "Positive"],
        counts,
        color=[GREY(.75), GREY(.4)]
    )

    ax.invert_yaxis()

    for i, n in enumerate(counts):
        ax.text(
            n + 9,
            i,
            f"{n} ({n/len(y):.1%})",
            va="center"
        )

    ax.set(
        xlim=(0, 660),
        xlabel="Patients",
        title=(
            f"Majority class baseline   "
            f"{counts.max()/len(y):.1%}"
        )
    )

    save(fig, "patients")

    # Separate boxplots for negative and positive outcomes.

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(11, 6),
        layout="constrained"
    )

    for ax, name in zip(axes.flat, NAMES):
        ax.set_axisbelow(True)

        ax.grid(
            axis="y",
            color=".84"
        )

        bp = ax.boxplot(
            [
                a.loc[y == k, name].dropna()
                for k in (0, 1)
            ],
            tick_labels=["Negative", "Positive"],
            patch_artist=True,
            medianprops=MEDIAN,
            flierprops=dict(markersize=3)
        )

        for patch, shade in zip(
            bp["boxes"],
            [.2, .48]
        ):
            patch.set_facecolor(GREY(shade))

        ax.set_title(name)

    save(fig, "boxplots")

    # Lower triangle of the masked Pearson correlations.

    fig, ax = plt.subplots(figsize=(8, 6))

    r = a.corr(method="pearson").to_numpy()

    ax.imshow(
        np.ma.array(
            r,
            mask=np.triu(np.ones_like(r), 1)
        ),
        cmap=GREY,
        vmin=-1,
        vmax=1
    )

    for i, j in zip(*np.tril_indices(8)):
        ax.text(
            j,
            i,
            f"{r[i,j]:.2f}",
            ha="center",
            va="center",
            color="white" if r[i,j] > .15 else "black"
        )

    ax.set_xticks(
        range(8),
        NAMES,
        rotation=35,
        ha="right"
    )

    ax.set_yticks(range(8), NAMES)

    ax.set_title(
        "Pearson correlations after masking"
    )

    save(fig, "pearson")


def concrete(d):
    # Remove unset parameters from the exported settings.

    if isinstance(d, dict):
        return {
            k: concrete(v)
            for k, v in d.items()
            if v is not None
        }

    if isinstance(d, list):
        return [
            concrete(v)
            for v in d
            if v is not None
        ]

    if isinstance(d, float) and not np.isfinite(d):
        raise ValueError(
            "Unexpected nonfinite setting"
        )

    return d


def evaluate(pipe, x, y, bands, tag):
    model = pipe[-1]

    pred = pipe.predict(x)
    prob = pipe.predict_proba(x)[:, 1]

    cm = m.confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = map(int, cm.ravel())

    # Recall and F1 are intentionally reported first.

    result = dict(
        Recall=m.recall_score(y, pred),
        F1=m.f1_score(y, pred),
        Precision=m.precision_score(
            y,
            pred,
            zero_division=0
        ),
        Accuracy=m.accuracy_score(y, pred),
        Specificity=tn / (tn + fp),
        BalancedAccuracy=m.balanced_accuracy_score(
            y,
            pred
        ),
        ROC_AUC=m.roc_auc_score(y, prob),
        AveragePrecision=m.average_precision_score(
            y,
            prob
        ),
        MCC=m.matthews_corrcoef(y, pred),
        ErrorRate=(fp + fn) / len(y),
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp
    )

    # Export concrete parameters from the fitted classifier.

    params = model.get_params()

    if isinstance(model, XGBClassifier):
        params["missing"] = (
            "Floating point missing values are treated "
            "as absent observations"
        )

    elif params["max_depth"] is None:
        params["max_depth"] = "Unlimited"

    result["get_params"] = concrete(params)

    # Export the imputation estimator and fitted iteration count.

    imp = pipe["inputs"].transformer_list[1][1]

    result["imputer"] = dict(
        estimator=type(imp.estimator).__name__,
        iterations=int(imp.n_iter_),
        max_iter=imp.max_iter,
        estimator_params=concrete(
            imp.estimator.get_params()
        )
    )

    # Export native XGBoost configuration.

    if isinstance(model, XGBClassifier):
        result["save_config"] = concrete(
            json.loads(
                model.get_booster().save_config()
            )
        )

    # Named importance for every measurement and missing flag.

    result["importance"] = dict(
        zip(
            FEATURES,
            map(float, model.feature_importances_),
            strict=True
        )
    )

    # Age errors use masked ages before imputation.

    errors = {}

    for b in BANDS:
        sel = (bands == b).to_numpy()

        n = int(sel.sum())

        wrong = int(
            (
                pred[sel] != y.to_numpy()[sel]
            ).sum()
        )

        errors[b] = dict(
            n=n,
            errors=wrong,
            rate=wrong / n if n else None
        )

    assert sum(
        v["errors"] for v in errors.values()
    ) == fp + fn

    assert sum(
        v["n"] for v in errors.values()
    ) == len(y)

    result["age_errors"] = errors

    # Save one confusion matrix per fitted model.

    fig, ax = plt.subplots(figsize=(4.6, 4))

    ax.imshow(
        cm,
        cmap=GREY,
        vmin=0,
        vmax=cm.max()
    )

    for i, j in np.ndindex(2, 2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=17,
            color=(
                "white"
                if cm[i, j] > .55 * cm.max()
                else "black"
            )
        )

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        ylabel="Actual",
        xlabel="Predicted",
        title=tag.replace("_", " ")
    )

    save(fig, "confusion_" + tag)

    return result


def curve(pipe, x, y):
    # Only the shared curve check is passed into this function.

    model = pipe[-1]

    z = pipe[:-1].transform(x)

    if isinstance(model, RandomForestClassifier):
        p = np.cumsum(
            [
                t.predict_proba(z)[:, 1]
                for t in model.estimators_[:50]
            ],
            axis=0
        ) / np.arange(1, 51)[:, None]

    else:
        p = [
            model.predict_proba(
                z,
                iteration_range=(0, k)
            )[:, 1]
            for k in range(1, 51)
        ]

    return [
        m.log_loss(
            y,
            np.asarray(v, dtype=float),
            labels=[0, 1]
        )
        for v in p
    ]


def panels(pct, runs, losses):
    for kind in (
        "log_loss",
        "importance",
        "age_errors"
    ):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12, 8),
            layout="constrained"
        )

        fig.suptitle(
            f"{pct}% cut   |   " +
            kind.replace("_", " ")
        )

        for ax, (key, r) in zip(
            axes.flat,
            runs.items()
        ):
            ax.set_title(
                key.replace("_", " ")
            )

            if kind == "log_loss":
                ax.plot(
                    range(1, 51),
                    losses[key],
                    "-o",
                    color=GREY(.85),
                    markevery=[
                        k - 1 for k in TICKS
                    ],
                    ms=5
                )

                ax.set(
                    xticks=TICKS,
                    xlim=(-1, 52),
                    ylabel="Shared check log loss",
                    xlabel=(
                        "Trees"
                        if key.startswith("RF")
                        else "Boosting rounds"
                    )
                )

                ax.margins(y=.15)
                ax.grid(color=".87")

            elif kind == "importance":
                pairs = sorted(
                    r[kind].items(),
                    key=lambda pair: pair[1]
                )

                ax.barh(
                    [n for n, v in pairs],
                    [v for n, v in pairs],
                    color=GREY(.7)
                )

                ax.tick_params(
                    axis="y",
                    labelsize=8
                )

            else:
                ax.axvline(
                    r["ErrorRate"],
                    color=".45",
                    ls="--",
                    zorder=0
                )

                for i, g in enumerate(
                    r[kind].values()
                ):
                    if g["n"]:
                        ax.plot(
                            g["rate"],
                            i,
                            "ko"
                        )

                    text = (
                        f"{g['errors']}/{g['n']}"
                        if g["n"]
                        else "Empty"
                    )

                    # Keep counts outside the reference line area.

                    ax.text(
                        1.08,
                        i,
                        text,
                        va="center"
                    )

                ax.set(
                    yticks=range(7),
                    yticklabels=BANDS,
                    ylim=(6.6, -.6),
                    xticks=np.arange(5) / 4,
                    xlim=(-.05, 1.36),
                    xlabel="Test error rate"
                )

        save(fig, f"{kind}_{pct}")


def select(cv):
    # Maximise mean recall, breaking ties using mean F1.

    return max(
        range(len(cv["params"])),
        key=lambda i: (
            cv["mean_test_recall"][i],
            cv["mean_test_f1"][i]
        )
    )


def main():
    raw = pd.read_excel(
        BOOK,
        sheet_name="Data",
        header=1,
        dtype=object,
        keep_default_na=False
    )

    raw.columns = NAMES + ["Target"]

    # Retain original Excel row numbers.

    raw.index += 3

    # Remove exact repeats before creating the splits.

    raw = raw.drop_duplicates()

    x = raw[NAMES]

    labels = {
        "0": 0,
        "no": 0,
        "false": 0,
        "neg": 0,
        "negative": 0,
        "1": 1,
        "yes": 1,
        "true": 1,
        "pos": 1,
        "positive": 1
    }

    y = raw.Target.map(
        lambda v: labels[str(v).strip().lower()]
    )

    # Descriptive data only.
    # Model preprocessing is performed inside each pipeline.

    a = mask(x)

    bands = pd.cut(
        a.Age,
        [18, 30, 40, 50, 60, 70, 101],
        right=False,
        labels=BANDS[:-1]
    ).astype(object).fillna(BANDS[-1])

    describe(a, y)

    rates = glucose_plot(a, y, bands)

    def split(ids, size):
        return train_test_split(
            ids,
            train_size=size,
            stratify=y.loc[ids],
            random_state=SEED
        )

    # Create the two overlapping stratified cuts.

    cuts = {
        p: split(
            x.index.to_numpy(),
            p / 100
        )
        for p in (76, 66)
    }

    overlap = np.intersect1d(
        cuts[76][0],
        cuts[66][0]
    )

    # Reserve twenty percent of the shared training overlap.

    _, check = split(overlap, .8)

    summary = dict(
        seed=SEED,
        curve_rows=check.tolist(),
        glucose_by_age=rates,
        cuts={}
    )

    models = {
        "RF": (
            RandomForestClassifier(
                random_state=SEED,
                n_jobs=1
            ),
            dict(
                n_estimators=[50, 100],
                max_depth=[None, 6],
                min_samples_leaf=[1, 5]
            )
        ),

        "XGB": (
            XGBClassifier(
                random_state=SEED,
                n_jobs=1,
                eval_metric="logloss",
                n_estimators=100,
                tree_method="hist",
                device="cpu"
            ),
            dict(
                n_estimators=[50, 100],
                max_depth=[3, 6],
                learning_rate=[.05, .3]
            )
        )
    }

    for pct, (train, test) in cuts.items():
        fit = train[~np.isin(train, check)]

        # Verify that training, test and curve rows are disjoint.

        assert (
            len(
                set(fit) |
                set(test) |
                set(check)
            )
            == len(x)
            == len(fit) + len(test) + len(check)
        )

        xf = x.loc[fit]
        yf = y.loc[fit]

        folds = list(
            StratifiedKFold(
                5,
                shuffle=True,
                random_state=SEED
            ).split(xf, yf)
        )

        runs = {}
        losses = {}

        for family, (model, grid) in models.items():
            base = pipeline(model)

            search = GridSearchCV(
                base,
                {
                    "model__" + k: v
                    for k, v in grid.items()
                },
                scoring=["recall", "f1"],
                refit=select,
                cv=folds,
                n_jobs=1,
                error_score="raise"
            ).fit(xf, yf)

            for mode, pipe in [
                ("plain", base.fit(xf, yf)),
                ("tuned", search.best_estimator_)
            ]:
                key = family + "_" + mode

                runs[key] = evaluate(
                    pipe,
                    x.loc[test],
                    y.loc[test],
                    bands.loc[test],
                    f"{pct}_{key}"
                )

                losses[key] = curve(
                    pipe,
                    x.loc[check],
                    y.loc[check]
                )

        panels(pct, runs, losses)

        summary["cuts"][str(pct)] = dict(
            fit_rows=fit.tolist(),
            test_rows=test.tolist(),
            validation_rows=[
                fit[v].tolist()
                for _, v in folds
            ],
            runs=runs,
            curve_log_loss=losses
        )

    # Enforce strict JSON serialization.

    (ROOT / "results_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),
        encoding="utf8"
    )


if __name__ == "__main__":
    main()