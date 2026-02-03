import matplotlib.pyplot as plt
import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.metrics import accuracy_score, recall_score, f1_score


from joblib import Parallel, delayed

def plot_pca(X,y,ax,title):
    ax.scatter(X[:, 0], X[:, 1], c=y, alpha=0.5, s = 30, edgecolor=(0,0,0,0.5))
    ax.set_ylabel('Principal Component 1')
    ax.set_xlabel('Principal Component 2')
    if title is not None:
        ax.set_title(title)

def fit_save_one(DATASET_NAME, variant, model_name, base_model, Xtr, ytr, SAVE_DIR):
    Xtr = np.asarray(Xtr)
    ytr = np.asarray(ytr)

    clf = clone(base_model)

    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0

    fname = f"{DATASET_NAME}__{variant}__{model_name}.joblib"
    path = os.path.join(SAVE_DIR, fname)
    joblib.dump(clf, path)

    return {
        "dataset": DATASET_NAME,
        "train_variant": variant,
        "model": model_name,
        "path": path,
        "n_train": int(len(ytr)),
        "n_features": int(Xtr.shape[1]),
        "fit_time_s": float(fit_time),
    }

# You said these already exist:
# X_test, y_test

# --------------------------
# Helpers
# --------------------------
def _get_score_vector(clf, X):
    """
    Returns a continuous score for ROC/PR:
    - predict_proba[:,1] if available
    - else decision_function if available
    - else fallback to predicted labels (not ideal, but avoids crashing)
    """
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        # rare edge cases
        return proba.ravel()
    if hasattr(clf, "decision_function"):
        s = clf.decision_function(X)
        return s.ravel()
    # fallback: discrete labels (curves will be degenerate)
    return clf.predict(X).ravel()

def _safe_roc_auc(y_true, scores):
    # returns np.nan if only one class present
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, scores)

def _safe_auprc(y_true, scores):
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return np.nan
    return average_precision_score(y_true, scores)

def load_manifest(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)

# --- Recall bar charts: 3 x 2 grid (one subplot per model) ---

def plot_recall_bars_grid(results_df, nrows=3, ncols=2):
    models = sorted(results_df["model"].unique())
    n_plots = nrows * ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 10), sharey=True)
    axes = axes.flatten()

    for ax, model_name in zip(axes, models):
        df = (
            results_df[results_df["model"] == model_name]
            .sort_values("train_variant")
        )

        x = np.arange(len(df))
        ax.bar(x, df["recall"].values)
        ax.set_xticks(x)
        ax.set_xticklabels(df["train_variant"].astype(str), rotation=45, ha="right")
        ax.set_title(model_name)
        ax.set_ylabel("Recall")

    # hide unused subplots (if any)
    for ax in axes[len(models):]:
        ax.axis("off")

    fig.suptitle("Recall by Resampling Variant (per Model)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

# --- ROC curves: 3 x 2 grid (one subplot per model, per-model legend) ---

def plot_roc_by_model(results_df, X_test, y_test, save_dir=None):
    models = sorted(results_df["model"].unique())

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, model_name in zip(axes, models):
        dfm = results_df[results_df["model"] == model_name].sort_values("train_variant")

        for _, r in dfm.iterrows():
            clf = joblib.load(r["path"])
            scores = _get_score_vector(clf, X_test)

            if len(np.unique(y_test)) < 2:
                continue

            fpr, tpr, _ = roc_curve(y_test, scores)
            label = (
                f"{r['train_variant']} (AUC={r['roc_auc']:.3f})"
                if pd.notna(r["roc_auc"])
                else f"{r['train_variant']} (AUC=nan)"
            )
            ax.plot(fpr, tpr, label=label)

        # chance line
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)

        ax.set_title(model_name)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")

        # ✅ legend per model
        ax.legend(fontsize=8, frameon=False)

    # hide unused subplots
    for ax in axes[len(models):]:
        ax.axis("off")

    fig.suptitle("ROC Curves by Model (All Resampling Variants)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(
            os.path.join(save_dir, f"ROC_grid.png"),
            dpi=150
        )

    plt.show()

# --- Precision–Recall (AUPRC) curves: 3 x 2 grid (one subplot per model, per-model legend) ---

def plot_pr_by_model(results_df, X_test, y_test, save_dir=None):
    models = sorted(results_df["model"].unique())

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, model_name in zip(axes, models):
        dfm = results_df[results_df["model"] == model_name].sort_values("train_variant")

        for _, r in dfm.iterrows():
            clf = joblib.load(r["path"])
            scores = _get_score_vector(clf, X_test)

            if len(np.unique(y_test)) < 2:
                continue

            precision, recall, _ = precision_recall_curve(y_test, scores)
            label = (
                f"{r['train_variant']} (AP={r['auprc']:.3f})"
                if pd.notna(r["auprc"])
                else f"{r['train_variant']} (AP=nan)"
            )
            ax.plot(recall, precision, label=label)

        ax.set_title(model_name)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")

        # ✅ legend per model
        ax.legend(fontsize=8, frameon=False)

    # hide unused subplots
    for ax in axes[len(models):]:
        ax.axis("off")

    fig.suptitle(
        "Precision–Recall Curves by Model (All Resampling Variants)",
        fontsize=14
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(
            os.path.join(save_dir, f"PR_grid.png"),
            dpi=150
        )

    plt.show()

def eval_one(rec, X_test, y_test):
    path = rec["path"]
    clf = joblib.load(path)

    # prediction runtime
    t0 = time.perf_counter()
    y_pred = clf.predict(X_test)
    pred_time = time.perf_counter() - t0

    scores = _get_score_vector(clf, X_test)

    acc = accuracy_score(y_test, y_pred)
    rec_score = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    roc_auc = _safe_roc_auc(y_test, scores)
    auprc = _safe_auprc(y_test, scores)

    return {
        "dataset": rec["dataset"],
        "train_variant": rec["train_variant"],
        "model": rec["model"],
        "path": path,
        "n_train": rec.get("n_train", np.nan),
        "n_features": rec.get("n_features", np.nan),
        "fit_time_s": rec.get("fit_time_s", np.nan),
        "pred_time_s": float(pred_time),
        "accuracy": float(acc),
        "recall": float(rec_score),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if roc_auc == roc_auc else np.nan,
        "auprc": float(auprc) if auprc == auprc else np.nan,
    }
