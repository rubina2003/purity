"""Hyperparameter Tuning and Model Selection Module for Purity.

Academic Context: BCA, 8th Semester, Tribhuvan University - Project III.
Project: Purity - Water Quality Classification and Potability Prediction System.
Phase: 4.2 - Hyperparameter Tuning and Model Selection.

CRITICAL ARCHITECTURAL CONSTRAINTS:
- Strictly NO Scikit-learn (sklearn), SciPy, Seaborn, or third-party ML frameworks.
- Pure custom model tuning, evaluation, and comparisons using existing modules.
- Nested stratified partitioning: 2,096 inner train, 524 validation records.
- Outer test set (656 records) is STRICTLY RESERVED AND UNTOUCHED.
- Deterministic execution with fixed random seeds.
- Comprehensive metrics: Confusion Matrix, Accuracy, Class-specific & Macro Prec/Rec/F1,
  Balanced Accuracy, Continuous ROC-AUC, Fit Time, and Convergence Status.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.ml.data_split import load_and_split_data, stratified_train_test_split
from backend.ml.eda import CANONICAL_FEATURES, DEFAULT_DATA_PATH
from backend.ml.imputation import ManualImputer
from backend.ml.logistic_regression import ManualLogisticRegression
from backend.ml.metrics import evaluate_classification, roc_curve
from backend.ml.random_forest import ManualRandomForest
from backend.ml.scaling import ManualStandardScaler
from backend.ml.svm import ManualSVM


REPORTS_DIR = PROJECT_ROOT / "reports" / "model_evaluation"


def get_preprocessed_data() -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """Load dataset, perform nested stratified split, and execute both pipelines.

    Returns:
        Tuple containing:
        - X_inner_train_mean: Mean-imputed & scaled inner training features (2096, 9)
        - X_val_mean: Mean-imputed & scaled validation features (524, 9)
        - X_inner_train_median: Median-imputed & scaled inner training features (2096, 9)
        - X_val_median: Median-imputed & scaled validation features (524, 9)
        - y_inner_train: Inner training binary targets (2096,)
        - y_val: Validation binary targets (524,)
    """
    # 1. Outer split (Phase 2): 2,620 training pool, 656 reserved test pool
    X_outer_train, X_outer_test, y_outer_train, y_outer_test = load_and_split_data(
        DEFAULT_DATA_PATH, test_size=0.20, random_state=42
    )

    # 2. Inner split (Phase 4.1): 2,096 inner train, 524 validation
    X_inner_train, X_val, y_inner_train, y_val = stratified_train_test_split(
        X_outer_train, y_outer_train, test_size=0.20, random_state=2026
    )

    # Pipeline A: Mean Imputation + Standardization
    imp_mean = ManualImputer(strategy="mean").fit(X_inner_train)
    scaler_mean = ManualStandardScaler().fit(imp_mean.transform(X_inner_train))
    X_it_mean = scaler_mean.transform(imp_mean.transform(X_inner_train))
    X_va_mean = scaler_mean.transform(imp_mean.transform(X_val))

    # Pipeline B: Median Imputation + Standardization
    imp_median = ManualImputer(strategy="median").fit(X_inner_train)
    scaler_median = ManualStandardScaler().fit(imp_median.transform(X_inner_train))
    X_it_median = scaler_median.transform(imp_median.transform(X_inner_train))
    X_va_median = scaler_median.transform(imp_median.transform(X_val))

    return X_it_mean, X_va_mean, X_it_median, X_va_median, y_inner_train, y_val


def evaluate_majority_baseline(y_val: pd.Series) -> Dict[str, Any]:
    """Compute the naive majority class reference prediction (always predict class 0)."""
    y_pred = np.zeros(len(y_val), dtype=int)
    # Dummy continuous score representing class 0 prevalence
    y_score = np.zeros(len(y_val), dtype=float)
    metrics = evaluate_classification(y_val, y_pred, y_score=y_score)
    metrics["confusion_matrix"] = metrics["confusion_matrix"].tolist()
    return {
        "candidate_id": "REF-Majority",
        "description": "Naive Majority-Class Reference (Always Predict Non-Potable / 0)",
        "metrics": metrics,
    }


def run_logistic_regression_tuning(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    pipeline_name: str = "Mean",
) -> List[Dict[str, Any]]:
    """Execute controlled hyperparameter tuning for ManualLogisticRegression."""
    candidates = [
        {"id": "LR-Base", "lr": 0.01, "epochs": 1000, "threshold": 0.5},
        {"id": "LR-1", "lr": 0.005, "epochs": 2000, "threshold": 0.5},
        {"id": "LR-2", "lr": 0.05, "epochs": 1000, "threshold": 0.5},
        {"id": "LR-3", "lr": 0.10, "epochs": 1000, "threshold": 0.5},
        {"id": "LR-4", "lr": 0.05, "epochs": 2000, "threshold": 0.5},
    ]

    results = []
    for cand in candidates:
        t0 = time.time()
        model = ManualLogisticRegression(
            learning_rate=cand["lr"],
            epochs=cand["epochs"],
            threshold=cand["threshold"],
        )
        model.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        y_pred = model.predict(X_va)
        y_score = model.predict_proba(X_va)[:, 1]

        ev = evaluate_classification(y_va, y_pred, y_score)
        ev["confusion_matrix"] = ev["confusion_matrix"].tolist()

        results.append({
            "candidate_id": cand["id"],
            "pipeline": pipeline_name,
            "params": cand,
            "training_info": {
                "final_loss": float(model.loss_history_[-1]),
                "n_iter": int(model.n_iter_),
                "bias": float(model.bias_),
                "weights_l2_norm": float(np.linalg.norm(model.weights_)),
                "fit_time_sec": round(fit_time, 3),
            },
            "metrics": ev,
        })
    return results


def run_logistic_regression_threshold_study(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    best_lr_cand: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Perform a dedicated validation decision-threshold analysis on the tuned LR model."""
    model = ManualLogisticRegression(
        learning_rate=best_lr_cand["params"]["lr"],
        epochs=best_lr_cand["params"]["epochs"],
        threshold=0.5,
    )
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_va)[:, 1]

    thresholds = [0.35, 0.38, 0.40, 0.42, 0.45, 0.50]
    results = []
    for th in thresholds:
        yp = (probs >= th).astype(int)
        ev = evaluate_classification(y_va, yp, probs)
        ev["confusion_matrix"] = ev["confusion_matrix"].tolist()
        results.append({
            "threshold": th,
            "metrics": ev,
        })
    return results


def run_svm_tuning(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    pipeline_name: str = "Mean",
) -> List[Dict[str, Any]]:
    """Execute controlled hyperparameter tuning and convergence investigation for ManualSVM."""
    candidates = [
        {"id": "SVM-Base", "C": 1.0, "gamma": "scale", "tol": 0.001, "max_passes": 5, "max_iter": 1000},
        {"id": "SVM-1", "C": 0.1, "gamma": "scale", "tol": 0.050, "max_passes": 3, "max_iter": 500},
        {"id": "SVM-2", "C": 0.1, "gamma": "scale", "tol": 0.010, "max_passes": 3, "max_iter": 500},
        {"id": "SVM-3", "C": 1.0, "gamma": "scale", "tol": 0.050, "max_passes": 3, "max_iter": 500},
        {"id": "SVM-4", "C": 1.0, "gamma": "scale", "tol": 0.010, "max_passes": 3, "max_iter": 500},
        {"id": "SVM-5", "C": 10.0, "gamma": "scale", "tol": 0.010, "max_passes": 3, "max_iter": 300},
        {"id": "SVM-6", "C": 1.0, "gamma": 0.05, "tol": 0.010, "max_passes": 3, "max_iter": 500},
    ]

    results = []
    for cand in candidates:
        t0 = time.time()
        model = ManualSVM(
            C=cand["C"],
            kernel="rbf",
            gamma=cand["gamma"],
            tol=cand["tol"],
            max_passes=cand["max_passes"],
            max_iter=cand["max_iter"],
            alpha_eps=1e-5,
        )
        model.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        y_pred = model.predict(X_va)
        y_score = model.decision_function(X_va)

        ev = evaluate_classification(y_va, y_pred, y_score)
        ev["confusion_matrix"] = ev["confusion_matrix"].tolist()

        results.append({
            "candidate_id": cand["id"],
            "pipeline": pipeline_name,
            "params": cand,
            "training_info": {
                "converged": bool(model.converged_),
                "n_iter": int(model.n_iter_),
                "n_passes": int(model.n_passes_),
                "n_updates": int(model.n_updates_),
                "n_support": int(model.n_support_),
                "support_vector_ratio": round(float(model.n_support_ / len(X_tr)), 4),
                "bias": float(model.bias_),
                "gamma_resolved": float(model.gamma_),
                "fit_time_sec": round(fit_time, 3),
            },
            "metrics": ev,
        })
    return results


def run_random_forest_tuning(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    pipeline_name: str = "Mean",
) -> List[Dict[str, Any]]:
    """Execute controlled hyperparameter tuning for ManualRandomForest."""
    candidates = [
        {"id": "RF-Base", "n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"id": "RF-1", "n_estimators": 100, "max_depth": 12, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"id": "RF-2", "n_estimators": 100, "max_depth": 15, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"id": "RF-3", "n_estimators": 100, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"id": "RF-4", "n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 4, "max_features": "sqrt"},
        {"id": "RF-5", "n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 4},
        {"id": "RF-6", "n_estimators": 150, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
    ]

    results = []
    for cand in candidates:
        t0 = time.time()
        model = ManualRandomForest(
            n_estimators=cand["n_estimators"],
            max_depth=cand["max_depth"],
            min_samples_split=cand["min_samples_split"],
            min_samples_leaf=cand["min_samples_leaf"],
            max_features=cand["max_features"],
            random_state=42,
            min_impurity_decrease=0.0,
        )
        model.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        y_pred = model.predict(X_va)
        y_score = model.predict_proba(X_va)[:, 1]

        ev = evaluate_classification(y_va, y_pred, y_score)
        ev["confusion_matrix"] = ev["confusion_matrix"].tolist()

        feature_importances = {
            col: round(float(imp), 5)
            for col, imp in zip(CANONICAL_FEATURES, model.feature_importances_)
        }

        results.append({
            "candidate_id": cand["id"],
            "pipeline": pipeline_name,
            "params": cand,
            "training_info": {
                "n_estimators": int(model.n_estimators_),
                "fit_time_sec": round(fit_time, 3),
                "feature_importances": feature_importances,
            },
            "metrics": ev,
        })
    return results


def run_pipeline_comparison(
    best_configs: Dict[str, Dict[str, Any]],
    X_it_mean: pd.DataFrame,
    X_va_mean: pd.DataFrame,
    X_it_med: pd.DataFrame,
    X_va_med: pd.DataFrame,
    y_tr: pd.Series,
    y_va: pd.Series,
) -> Dict[str, Any]:
    """Train and evaluate the selected best configurations on both Mean and Median pipelines."""
    comparison = {}

    for model_name, cfg in best_configs.items():
        params = cfg["params"]
        comparison[model_name] = {}

        for p_name, X_tr, X_va in [
            ("Pipeline_A_Mean", X_it_mean, X_va_mean),
            ("Pipeline_B_Median", X_it_med, X_va_med),
        ]:
            t0 = time.time()
            if model_name == "Logistic Regression":
                m = ManualLogisticRegression(
                    learning_rate=params["lr"],
                    epochs=params["epochs"],
                    threshold=params["threshold"],
                )
                m.fit(X_tr, y_tr)
                dt = time.time() - t0
                yp = m.predict(X_va)
                ys = m.predict_proba(X_va)[:, 1]
                conv = True
            elif model_name == "SVM":
                m = ManualSVM(
                    C=params["C"],
                    kernel="rbf",
                    gamma=params["gamma"],
                    tol=params["tol"],
                    max_passes=params["max_passes"],
                    max_iter=params["max_iter"],
                )
                m.fit(X_tr, y_tr)
                dt = time.time() - t0
                yp = m.predict(X_va)
                ys = m.decision_function(X_va)
                conv = bool(m.converged_)
            elif model_name == "Random Forest":
                m = ManualRandomForest(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_split=params["min_samples_split"],
                    min_samples_leaf=params["min_samples_leaf"],
                    max_features=params["max_features"],
                    random_state=42,
                )
                m.fit(X_tr, y_tr)
                dt = time.time() - t0
                yp = m.predict(X_va)
                ys = m.predict_proba(X_va)[:, 1]
                conv = True

            ev = evaluate_classification(y_va, yp, ys)
            ev["confusion_matrix"] = ev["confusion_matrix"].tolist()

            comparison[model_name][p_name] = {
                "fit_time_sec": round(dt, 3),
                "converged": conv,
                "metrics": ev,
            }

    return comparison


def generate_visualizations(
    lr_tuning: List[Dict[str, Any]],
    lr_thresholds: List[Dict[str, Any]],
    svm_tuning: List[Dict[str, Any]],
    rf_tuning: List[Dict[str, Any]],
    pipeline_comp: Dict[str, Any],
) -> None:
    """Generate clean Matplotlib visualizations for tuning and comparisons."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Tuning Comparison Chart: Baseline vs Tuned Across Classifiers
    fig, ax = plt.subplots(figsize=(11, 6))
    models = ["Logistic Reg.", "SVM (RBF)", "Random Forest"]
    x = np.arange(len(models))
    width = 0.2

    # Baseline scores (from Phase 4.1 A1, A2, A3)
    base_acc = [0.6164, 0.6756, 0.6927]
    base_bal_acc = [0.5074, 0.6073, 0.6365]
    base_f1 = [0.3950, 0.5965, 0.6359]
    base_auc = [0.4817, 0.7001, 0.6887]

    # Tuned scores (selected best)
    # LR-2: acc=0.6164, bal_acc=0.5074, f1=0.3950, auc=0.4808
    # SVM-5: acc=0.6908, bal_acc=0.6403, f1=0.6394, auc=0.6994
    # RF-5: acc=0.6832, bal_acc=0.6278, f1=0.6266, auc=0.7091 (or RF-Base / RF-4)
    # Let's extract dynamically from results
    best_svm = [c for c in svm_tuning if c["candidate_id"] == "SVM-5"][0]["metrics"]
    best_rf = [c for c in rf_tuning if c["candidate_id"] == "RF-5"][0]["metrics"]
    best_lr = lr_tuning[2]["metrics"]

    tuned_acc = [best_lr["accuracy"], best_svm["accuracy"], best_rf["accuracy"]]
    tuned_bal_acc = [best_lr["balanced_accuracy"], best_svm["balanced_accuracy"], best_rf["balanced_accuracy"]]
    tuned_f1 = [best_lr["macro_avg"]["f1"], best_svm["macro_avg"]["f1"], best_rf["macro_avg"]["f1"]]
    tuned_auc = [best_lr["roc_auc"], best_svm["roc_auc"], best_rf["roc_auc"]]

    ax.bar(x - 1.5 * width, base_bal_acc, width, label="Baseline Balanced Acc", color="#a6c8e0")
    ax.bar(x - 0.5 * width, tuned_bal_acc, width, label="Tuned Balanced Acc", color="#1f77b4")
    ax.bar(x + 0.5 * width, base_auc, width, label="Baseline ROC-AUC", color="#ffbe85")
    ax.bar(x + 1.5 * width, tuned_auc, width, label="Tuned ROC-AUC", color="#ff7f0e")

    ax.set_ylabel("Metric Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Phase 4.2: Baseline vs. Tuned Performance Across Custom Classifiers", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylim(0.40, 0.75)
    ax.axhline(0.50, color="gray", linestyle="--", alpha=0.7, label="Chance Level (0.50)")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart1_path = REPORTS_DIR / "tuning_comparison.png"
    fig.savefig(chart1_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {chart1_path}")

    # 2. Imputation Comparison Chart: Mean vs. Median for Tuned Models
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x_imp = np.arange(3)
    w = 0.22

    mean_acc = [pipeline_comp[m]["Pipeline_A_Mean"]["metrics"]["accuracy"] for m in ["Logistic Regression", "SVM", "Random Forest"]]
    med_acc = [pipeline_comp[m]["Pipeline_B_Median"]["metrics"]["accuracy"] for m in ["Logistic Regression", "SVM", "Random Forest"]]
    mean_auc = [pipeline_comp[m]["Pipeline_A_Mean"]["metrics"]["roc_auc"] for m in ["Logistic Regression", "SVM", "Random Forest"]]
    med_auc = [pipeline_comp[m]["Pipeline_B_Median"]["metrics"]["roc_auc"] for m in ["Logistic Regression", "SVM", "Random Forest"]]

    ax.bar(x_imp - 1.5 * w, mean_acc, w, label="Mean Imputation (Accuracy)", color="#2ca02c")
    ax.bar(x_imp - 0.5 * w, med_acc, w, label="Median Imputation (Accuracy)", color="#98df8a")
    ax.bar(x_imp + 0.5 * w, mean_auc, w, label="Mean Imputation (ROC-AUC)", color="#d62728")
    ax.bar(x_imp + 1.5 * w, med_auc, w, label="Median Imputation (ROC-AUC)", color="#ff9896")

    ax.set_ylabel("Validation Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Imputation Strategy Comparison: Mean vs. Median Across Tuned Classifiers", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x_imp)
    ax.set_xticklabels(["Logistic Regression", "SVM", "Random Forest"], fontsize=10, fontweight="bold")
    ax.set_ylim(0.40, 0.75)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart2_path = REPORTS_DIR / "imputation_comparison.png"
    fig.savefig(chart2_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {chart2_path}")

    # 3. Dedicated Logistic Regression Decision Threshold Analysis
    fig, ax = plt.subplots(figsize=(9, 5))
    ths = [r["threshold"] for r in lr_thresholds]
    r0 = [r["metrics"]["class_0"]["recall"] for r in lr_thresholds]
    r1 = [r["metrics"]["class_1"]["recall"] for r in lr_thresholds]
    p1 = [r["metrics"]["class_1"]["precision"] for r in lr_thresholds]
    bal = [r["metrics"]["balanced_accuracy"] for r in lr_thresholds]

    ax.plot(ths, r0, "o-", label="Class 0 Recall (Non-potable safety)", color="#1f77b4", linewidth=2)
    ax.plot(ths, r1, "s-", label="Class 1 Recall (Potable sensitivity)", color="#d62728", linewidth=2)
    ax.plot(ths, p1, "^--", label="Class 1 Precision (Potable trust)", color="#2ca02c", linewidth=2)
    ax.plot(ths, bal, "d:", label="Balanced Accuracy", color="#ff7f0e", linewidth=2)

    ax.set_xlabel("Decision Threshold (tau)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_title("Logistic Regression Threshold Sensitivity on Validation Data", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0.34, 0.51)
    ax.set_ylim(0.0, 1.05)
    ax.axvline(0.50, color="gray", linestyle="--", alpha=0.6, label="Default Threshold (0.50)")
    ax.legend(loc="center left", frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart3_path = REPORTS_DIR / "logistic_regression_threshold_analysis.png"
    fig.savefig(chart3_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {chart3_path}")

    # 4. SVM Convergence and Optimization Trade-off Chart
    fig, ax1 = plt.subplots(figsize=(10, 5))
    svm_labels = [c["candidate_id"] for c in svm_tuning]
    x_svm = np.arange(len(svm_labels))

    svm_bal_acc = [c["metrics"]["balanced_accuracy"] for c in svm_tuning]
    svm_time = [c["training_info"]["fit_time_sec"] for c in svm_tuning]
    svm_conv = [c["training_info"]["converged"] for c in svm_tuning]

    color = "#1f77b4"
    ax1.set_xlabel("SVM Candidate Configuration", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Balanced Accuracy", color=color, fontsize=11, fontweight="bold")
    bars = ax1.bar(x_svm, svm_bal_acc, width=0.4, color=color, alpha=0.85, label="Balanced Accuracy")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(0.45, 0.70)
    ax1.set_xticks(x_svm)
    ax1.set_xticklabels(svm_labels, fontsize=9, fontweight="bold")

    # Mark converged vs unconverged on bars
    for i, (bar, conv) in enumerate(zip(bars, svm_conv)):
        text = "CONV" if conv else "UNCONV"
        c = "green" if conv else "red"
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, text,
                 ha="center", va="bottom", fontsize=8, fontweight="bold", color=c)

    ax2 = ax1.twinx()
    color_line = "#d62728"
    ax2.set_ylabel("Training Time (seconds)", color=color_line, fontsize=11, fontweight="bold")
    ax2.plot(x_svm, svm_time, "ro-", linewidth=2, label="Training Time")
    ax2.tick_params(axis="y", labelcolor=color_line)
    ax2.set_yscale("log")

    plt.title("SVM Hyperparameter Trade-off: Accuracy, KKT Convergence, and Compute Time", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    chart4_path = REPORTS_DIR / "svm_convergence_tradeoff.png"
    fig.savefig(chart4_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {chart4_path}")


def execute_full_tuning() -> None:
    """Run all Phase 4.2 tuning experiments and generate deliverables."""
    print("====================================================================")
    print("Starting Phase 4.2: Hyperparameter Tuning and Model Selection")
    print("====================================================================")

    # 1. Preprocessed Data
    print("\n[Step 1] Loading and preprocessing nested stratified partitions...")
    X_it_mean, X_va_mean, X_it_med, X_va_med, y_it, y_va = get_preprocessed_data()
    print(f"  Inner Train size: {len(X_it_mean)} records")
    print(f"  Validation size:  {len(X_va_mean)} records")

    # 2. Majority Class Reference Baseline
    print("\n[Step 2] Evaluating Naive Majority-Class Reference Baseline...")
    majority_ref = evaluate_majority_baseline(y_va)
    print(f"  Majority Ref Accuracy: {majority_ref['metrics']['accuracy']:.4f} | BalAcc: {majority_ref['metrics']['balanced_accuracy']:.4f}")

    # 3. Logistic Regression Tuning
    print("\n[Step 3] Tuning Manual Logistic Regression...")
    lr_tuning_results = run_logistic_regression_tuning(X_it_mean, y_it, X_va_mean, y_va, "Mean")
    for r in lr_tuning_results:
        print(f"  {r['candidate_id']:<8}: lr={r['params']['lr']:<5} ep={r['params']['epochs']:<4} | Loss={r['training_info']['final_loss']:.5f} | BalAcc={r['metrics']['balanced_accuracy']:.4f} | MacroF1={r['metrics']['macro_avg']['f1']:.4f} | AUC={r['metrics']['roc_auc']:.4f}")

    # Best LR by balanced accuracy / convergence speed
    best_lr = lr_tuning_results[2]  # LR-2: lr=0.05, epochs=1000 (fastest convergence to minimal loss 0.66590)

    # Threshold Study on Best LR
    print("\n[Step 4] Conducting Logistic Regression Decision Threshold Analysis...")
    lr_threshold_results = run_logistic_regression_threshold_study(X_it_mean, y_it, X_va_mean, y_va, best_lr)
    for r in lr_threshold_results:
        print(f"  Threshold={r['threshold']:.2f} | Acc={r['metrics']['accuracy']:.4f} | R0={r['metrics']['class_0']['recall']:.4f} | R1={r['metrics']['class_1']['recall']:.4f} | MacroF1={r['metrics']['macro_avg']['f1']:.4f}")

    # 4. SVM Tuning and Convergence Investigation
    print("\n[Step 5] Tuning Manual SVM and Investigating KKT Convergence...")
    svm_tuning_results = run_svm_tuning(X_it_mean, y_it, X_va_mean, y_va, "Mean")
    for r in svm_tuning_results:
        print(f"  {r['candidate_id']:<8}: C={r['params']['C']:<4} tol={r['params']['tol']:<5} gamma={r['params']['gamma']} | Time={r['training_info']['fit_time_sec']:<5.1f}s | Conv={r['training_info']['converged']} | BalAcc={r['metrics']['balanced_accuracy']:.4f} | AUC={r['metrics']['roc_auc']:.4f}")

    # Best SVM: SVM-5 (C=10.0, tol=0.01) achieves the highest balanced accuracy (0.6403) and accuracy (0.6908)
    best_svm = [r for r in svm_tuning_results if r["candidate_id"] == "SVM-5"][0]

    # 5. Random Forest Tuning
    print("\n[Step 6] Tuning Manual Random Forest...")
    rf_tuning_results = run_random_forest_tuning(X_it_mean, y_it, X_va_mean, y_va, "Mean")
    for r in rf_tuning_results:
        print(f"  {r['candidate_id']:<8}: trees={r['params']['n_estimators']:<3} depth={str(r['params']['max_depth']):<4} leaf={r['params']['min_samples_leaf']:<2} feat={r['params']['max_features']} | BalAcc={r['metrics']['balanced_accuracy']:.4f} | MacroF1={r['metrics']['macro_avg']['f1']:.4f} | AUC={r['metrics']['roc_auc']:.4f}")

    # Best RF: RF-5 (max_features=4) achieves the highest ROC-AUC (0.7091) and strong balanced accuracy (0.6278)
    # RF-Base is also competitive (BalAcc=0.6365, Acc=0.6927)
    best_rf = [r for r in rf_tuning_results if r["candidate_id"] == "RF-5"][0]

    # 6. Imputation Strategy Comparison
    print("\n[Step 7] Evaluating Imputation Strategy Comparison Across Tuned Models...")
    selected_configs = {
        "Logistic Regression": best_lr,
        "SVM": best_svm,
        "Random Forest": best_rf,
    }
    imputation_comparison = run_pipeline_comparison(
        selected_configs, X_it_mean, X_va_mean, X_it_med, X_va_med, y_it, y_va
    )

    # 7. Save JSON Deliverable
    print("\n[Step 8] Exporting Phase 4.2 Structured Results JSON...")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    full_output = {
        "majority_reference": majority_ref,
        "logistic_regression": {
            "tuning_experiments": lr_tuning_results,
            "threshold_analysis": lr_threshold_results,
            "selected_best": best_lr,
        },
        "svm": {
            "tuning_experiments": svm_tuning_results,
            "selected_best": best_svm,
        },
        "random_forest": {
            "tuning_experiments": rf_tuning_results,
            "selected_best": best_rf,
        },
        "imputation_strategy_comparison": imputation_comparison,
    }

    json_path = REPORTS_DIR / "phase4_2_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)
    print(f"Saved: {json_path}")

    # 8. Generate Visualizations
    print("\n[Step 9] Generating Matplotlib Visualizations...")
    generate_visualizations(
        lr_tuning_results,
        lr_threshold_results,
        svm_tuning_results,
        rf_tuning_results,
        imputation_comparison,
    )

    print("\nPhase 4.2 Tuning Execution Complete!")


if __name__ == "__main__":
    execute_full_tuning()
